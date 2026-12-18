#!/usr/bin/env python3
"""Round-3 training on ONE small old GPU (GTX 1070, 8 GB, no Unsloth/Triton): 4-bit base, fp32 maths, loss only on assistant tokens.
Continues from the round-2 adapter. Resumable: every --save-every steps it writes /work/t/adapter_latest + state.json.
  python train_1070.py --data sft/round3 --adapter adapter_round2_dir --out /work/t --epochs 1
Prints seconds per step and an ETA from step 1 on."""
import argparse, json, math, os, random, sys, time, glob, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_data import build_example
ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True); ap.add_argument("--adapter", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--model", default="unsloth/Qwen3.5-4B"); ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--accum", type=int, default=8); ap.add_argument("--max-len", type=int, default=3072); ap.add_argument("--save-every", type=int, default=10)
ap.add_argument("--max-rows", type=int, default=0, help="use only the first N rows after shuffling (0 = all)"); ap.add_argument("--tiny", action="store_true", help="CPU smoke test with a random tiny model")
ap.add_argument("--vchunk", type=int, default=32768)
a = ap.parse_args()
import torch, torch.nn.functional as F
from transformers import AutoTokenizer
a.out.mkdir(parents=True, exist_ok=True); LOG = a.out / "train.log"; T0 = time.time()
def log(*x):
    s = f"[{(time.time()-T0)/60:6.1f} min] " + " ".join(str(i) for i in x); print(s, flush=True); open(LOG, "a").write(s + "\n")
dev = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "torch", torch.__version__)

# ---- tokenizer + data (same builder as the other trainer; the tokenizer ships inside the adapter folder)
tt = AutoTokenizer.from_pretrained(str(a.adapter)); tt = getattr(tt, "tokenizer", tt)
render = lambda m, t, g: tt.apply_chat_template(m, tools=t, tokenize=False, add_generation_prompt=g, enable_thinking=False)
def tokenize(x):
    e = tt(x, return_offsets_mapping=True, add_special_tokens=False); return e["input_ids"], e["offset_mapping"]
rows, skipped = [], 0
for line in (a.data / "train.jsonl").read_text().splitlines():
    r = json.loads(line); ex = build_example(r["messages"], r["tools"], render, tokenize, a.max_len)
    if ex is None: skipped += 1
    else: rows.append(ex)
random.Random(1).shuffle(rows)
if a.max_rows: rows = rows[:a.max_rows]
assert len(rows) > (5 if a.tiny else 50), "too few examples"
log(f"examples {len(rows)} (skipped {skipped} too long or not nesting) | tokens/epoch {sum(len(x['input_ids']) for x in rows)}")

# ---- model: 4-bit NF4 base, fp32 compute (Pascal has no useful fp16/bf16 speed), same class as round 2 so the adapter keys match
from peft import PeftModel
if a.tiny:
    from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    cfg = Qwen3_5Config(text_config=dict(vocab_size=len(tt), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                        max_position_embeddings=4096, tie_word_embeddings=True),
                        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64))
    model = Qwen3_5ForConditionalGeneration(cfg).float()
else:
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=False, llm_int8_skip_modules=["lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(a.model, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    for n, p in model.named_parameters():      # small fp16 params (norms, conv, A_log...) -> fp32 so every op has one dtype; the big embedding stays fp16 (cast on the fly)
        if p.dtype == torch.float16 and "embed_tokens" not in n and p.numel() < 60_000_000: p.data = p.data.float()
    emb = model.get_input_embeddings(); emb.register_forward_hook(lambda m, i, o: o.float())
log("base loaded; gpu memory MB", int(torch.cuda.memory_allocated() / 2**20) if dev == "cuda" else 0)
model.config.use_cache = False
try: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
except Exception as e: log("gradient checkpointing:", e)
model.enable_input_require_grads()
state_f = a.out / "state.json"; start_step = 0
ad = a.adapter
if state_f.exists() and (a.out / "adapter_latest").exists():
    start_step = json.loads(state_f.read_text())["step"]; ad = a.out / "adapter_latest"; log("RESUMING from step", start_step)
if a.tiny and not (ad / "adapter_model.safetensors").exists():
    from peft import LoraConfig, get_peft_model
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"], task_type="CAUSAL_LM"))
else:
    pm = PeftModel.from_pretrained(model, str(ad), is_trainable=True)
params = [p for p in pm.parameters() if p.requires_grad]
for p in params:
    if p.dtype != torch.float32: p.data = p.data.float()
log("trainable parameters", sum(p.numel() for p in params), "| adapter tensors", len(params))
assert sum(p.numel() for p in params) > (10_000 if a.tiny else 1_000_000)
inner = pm.base_model.model.model          # Qwen3_5Model (text decoder + vision tower)
W = pm.base_model.model.get_output_embeddings().weight   # (vocab, hidden), fp16, frozen, maybe tied to the embedding

def ce_loss(h, tgt):
    """cross entropy of hidden states h (n, d) against tgt, vocab in chunks, fp32: the full logits matrix would not fit in 8 GB"""
    m = torch.full((h.shape[0],), -1e30, device=h.device); s = torch.zeros(h.shape[0], device=h.device); tl = torch.zeros(h.shape[0], device=h.device)
    for i in range(0, W.shape[0], a.vchunk):
        lg = F.linear(h, W[i:i + a.vchunk].float())
        nm = torch.maximum(m, lg.max(-1).values); s = s * torch.exp(m - nm) + torch.exp(lg - nm[:, None]).sum(-1); m = nm
        inr = (tgt >= i) & (tgt < i + a.vchunk)
        if inr.any(): tl = tl + torch.where(inr, lg.gather(1, (tgt - i).clamp(0, lg.shape[1] - 1)[:, None])[:, 0], torch.zeros_like(tl))
    return (m + torch.log(s) - tl).mean()

steps_total = int(math.ceil(len(rows) * a.epochs / a.accum)); warm = max(1, int(0.05 * steps_total))
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
def lr_at(st): return a.lr * (st + 1) / warm if st < warm else 0.5 * a.lr * (1 + math.cos(math.pi * (st - warm) / max(1, steps_total - warm)))
def save(step, final=False):
    d = a.out / ("adapter" if final else "adapter_latest"); tmp = a.out / "adapter_tmp"; shutil.rmtree(tmp, ignore_errors=True)
    pm.save_pretrained(str(tmp)); tt.save_pretrained(str(tmp))
    for f in glob.glob(str(a.adapter / "chat_template.jinja")) + glob.glob(str(a.adapter / "processor_config.json")): shutil.copy(f, tmp)
    shutil.rmtree(d, ignore_errors=True); tmp.rename(d); state_f.write_text(json.dumps({"step": step}))
pm.train(); order = [rows[i % len(rows)] for i in range(steps_total * a.accum)]
log(f"TRAINING: {steps_total} optimizer steps ({a.accum} sequences each), lr {a.lr}, epochs {a.epochs}, max-len {a.max_len}")
t_step = time.time(); ema = None; oom = 0; bad = 0; losses = []
for st in range(start_step, steps_total):
    for g in opt.param_groups: g["lr"] = lr_at(st)
    tot = 0.0; used = 0
    for k in range(a.accum):
        ex = order[st * a.accum + k]; ids = torch.tensor([ex["input_ids"]], device=dev); lab = torch.tensor(ex["labels"], device=dev)
        try:
            hs = inner(input_ids=ids).last_hidden_state[0].float()
            sel = lab[1:] != -100
            loss = ce_loss(hs[:-1][sel], lab[1:][sel])
            if not torch.isfinite(loss): bad += 1; log('non-finite loss, example skipped (total', bad, ')'); continue
            (loss / a.accum).backward(); tot += float(loss); used += 1
        except torch.cuda.OutOfMemoryError:
            oom += 1; opt.zero_grad(set_to_none=False) if False else None; torch.cuda.empty_cache(); log("OOM on a", len(ex["input_ids"]), "token example, skipped (total", oom, ")")
    gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if used == 0 or not math.isfinite(gn): log('step', st + 1, 'skipped: no usable example or non-finite gradient'); opt.zero_grad(set_to_none=True); continue
    opt.step(); opt.zero_grad(set_to_none=True)
    dt = time.time() - t_step; t_step = time.time(); ema = dt if ema is None else 0.8 * ema + 0.2 * dt; losses.append(tot / max(1, used))
    eta_h = ema * (steps_total - st - 1) / 3600
    log(f"step {st+1}/{steps_total} loss {losses[-1]:.4f} gradnorm {gn:.2f} lr {lr_at(st):.2e} {dt:.0f}s/step ETA {eta_h:.1f} h" + (f" gpuMB {int(torch.cuda.max_memory_allocated()/2**20)}" if dev == "cuda" else ""))
    if (st + 1) % a.save_every == 0 and st + 1 < steps_total: save(st + 1)
save(steps_total, final=True); log("DONE. adapter in", a.out / "adapter", "| mean loss first 5 steps", round(sum(losses[:5]) / max(1, len(losses[:5])), 4), "last 5", round(sum(losses[-5:]) / max(1, len(losses[-5:])), 4))
