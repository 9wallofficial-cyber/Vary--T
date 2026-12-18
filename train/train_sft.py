#!/usr/bin/env python3
"""LoRA fine-tune of Qwen3.5-4B on verified agent runs (Kaggle / Colab GPU).
    python train_sft.py --data sft/round1 --out lora_round1 [--epochs 2] [--lr 1e-4] [--model unsloth/Qwen3.5-4B] [--load-4bit]
Default is 16-bit LoRA (Unsloth advises AGAINST 4-bit for Qwen3.5). On a 16 GB T4 add --load-4bit only if you run out of memory.
Trains ONLY on the assistant turns. Saves the adapter, then a merged 16-bit model, then a Q4_K_M GGUF."""
import argparse, json, math, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_data import build_example

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--model", default="unsloth/Qwen3.5-4B"); ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--max-len", type=int, default=4096); ap.add_argument("--batch", type=int, default=1); ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--max-steps", type=int, default=-1); ap.add_argument("--save-steps", type=int, default=0)
ap.add_argument("--load-4bit", action="store_true"); ap.add_argument("--no-gguf", action="store_true")
ap.add_argument("--kto-bad", type=Path, default=None, help="after SFT: KTO with these FAILED runs (jsonl) as undesirable, passed SFT rows as desirable")
ap.add_argument("--kto-good", type=int, default=900, help="how many passed rows to use as desirable in KTO (stratified like the failed runs)")
ap.add_argument("--kto-lr", type=float, default=5e-6); ap.add_argument("--kto-beta", type=float, default=0.1); ap.add_argument("--kto-epochs", type=float, default=1.0)
ap.add_argument("--warm-from", type=Path, default=None, help="folder with adapter_model.safetensors: load these LoRA weights into the new LoRA before training (same r/alpha)")
ap.add_argument("--init-adapter", type=Path, default=None, help="continue training from this LoRA adapter folder (round 3 starts from round 2)")
a = ap.parse_args()

from unsloth import FastModel            # import first (it patches transformers)
import torch
from transformers import Trainer, TrainingArguments

model, tok = FastModel.from_pretrained(str(a.init_adapter) if a.init_adapter else a.model, max_seq_length=a.max_len, load_in_4bit=a.load_4bit, dtype=None)
if a.init_adapter: print("continuing from adapter:", a.init_adapter, flush=True)
text_tok = getattr(tok, "tokenizer", tok)           # Qwen3.5 loads a processor: the text tokenizer sits inside

def render(msgs, tools, gen):
    return text_tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
def tokenize(text):
    e = text_tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return e["input_ids"], e["offset_mapping"]

def load(name):
    rows, skipped = [], 0
    for line in (a.data / f"{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        ex = build_example(r["messages"], r["tools"], render, tokenize, a.max_len)
        if ex is None: skipped += 1
        else: rows.append(ex)
    print(f"{name}: {len(rows)} examples, skipped {skipped} (template mismatch or too long)", flush=True)
    return rows
train, val = load("train"), load("val")
assert len(train) > 50, "too few examples: check the template message above"
tr_tok = sum(sum(x != -100 for x in e["labels"]) for e in train); print("trained tokens (assistant only):", tr_tok)

if a.init_adapter and hasattr(model, "peft_config"):
    print("adapter already attached; keeping it (no new LoRA created)", flush=True)
else:
  model = FastModel.get_peft_model(model, r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, finetune_vision_layers=False, finetune_language_layers=True,
                                 finetune_attention_modules=True, finetune_mlp_modules=True, bias="none", random_state=3407, use_gradient_checkpointing="unsloth")
if a.warm_from:      # start from an earlier adapter (e.g. the 68.4 % model); on any problem: train from scratch instead of crashing
    try:
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        sd = load_file(str(a.warm_from / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        bad = [k for k in getattr(res, "unexpected_keys", []) if "lora" in k]
        if bad:
            raise RuntimeError(f"{len(bad)} of {len(sd)} adapter tensors did not match, e.g. {bad[0]}")
        print(f"WARM START from {a.warm_from}: {len(sd)} LoRA tensors loaded", flush=True)
    except Exception as e:
        print("WARM START FAILED, training from scratch instead:", repr(e)[:300], flush=True)
        a.warm_from = None
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad); print("trainable parameters:", n_train, flush=True)
assert n_train > 1_000_000, "no trainable LoRA weights: the adapter did not attach as trainable"

def collate(b):
    n = max(len(x["input_ids"]) for x in b); pad = text_tok.pad_token_id or 0
    return {"input_ids": torch.tensor([x["input_ids"] + [pad] * (n - len(x["input_ids"])) for x in b]),
            "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in b]),
            "labels": torch.tensor([x["labels"] + [-100] * (n - len(x["labels"])) for x in b])}

class DS(torch.utils.data.Dataset):
    def __init__(s, rows): s.rows = rows
    def __len__(s): return len(s.rows)
    def __getitem__(s, i): return s.rows[i]
random.Random(1).shuffle(train)
args = TrainingArguments(output_dir=str(a.out / "ckpt"), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, num_train_epochs=a.epochs,
                         learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * math.ceil(len(train) / (a.batch * a.accum)) * a.epochs)), logging_steps=5, eval_strategy="epoch" if val else "no",
                         save_strategy="steps" if a.save_steps else "no", save_steps=a.save_steps or 500, save_total_limit=2, max_steps=a.max_steps, fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(), optim="adamw_8bit",
                         weight_decay=0.01, report_to="none", remove_unused_columns=False)
ckpts = sorted((a.out / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if (a.out / "ckpt").exists() else []
if ckpts: print("RESUMING from", ckpts[-1], flush=True)        # a stopped machine (spot instance) continues where it stopped
# optional wall-clock limits: /work/STOP_AT holds "SFT_END KTO_END" (unix seconds). SFT stops at SFT_END (the adapter is still
# saved); KTO is skipped if fewer than 15 min are left, and stops at KTO_END. Written by hand or by the orchestrator.
from transformers import TrainerCallback
STOP = [float(x) for x in open("/work/STOP_AT").read().split()[:2]] if os.path.exists("/work/STOP_AT") else [0.0, 0.0]
if STOP[0]: print("time limits:", time.strftime("SFT until %H:%M", time.localtime(STOP[0])), time.strftime("KTO until %H:%M", time.localtime(STOP[1])), flush=True)
# AUTO: /work/AUTO_INIT names an adapter folder. If, measured over steps 3..8, training from scratch would get through less
# than 60 % of its plan before the time limit, restart warm from that adapter with a lower LR and as many steps as fit.
AUTO = open("/work/AUTO_INIT").read().strip() if os.path.exists("/work/AUTO_INIT") and "--warm-from" not in sys.argv and not a.init_adapter else ""
RESTART = str(a.out / "RESTART_WARM")
class _Clock(TrainerCallback):
    t3 = None
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 3: self.t3 = time.time()
        if AUTO and STOP[0] and state.global_step == 8 and self.t3:
            rate = (time.time() - self.t3) / 5
            fit = (STOP[0] - time.time()) / rate
            need = state.max_steps - state.global_step
            print(f"SFT speed: {rate:.1f} s/step; {fit:.0f} steps fit before the time limit, the plan needs {need}", flush=True)
            if fit < 0.6 * need:
                a.out.mkdir(parents=True, exist_ok=True); open(RESTART, "w").write(str(int(fit * 0.92)))
                print("SFT: too slow to train from scratch in time -> restarting WARM from", AUTO, flush=True)
                control.should_training_stop = True
                return control
        if STOP[0] and time.time() > STOP[0]:
            print(f"SFT: time limit reached at step {state.global_step}/{state.max_steps}; stopping and saving", flush=True)
            control.should_training_stop = True
        return control
Trainer(model=model, args=args, train_dataset=DS(train), eval_dataset=DS(val) if val else None, data_collator=collate, callbacks=[_Clock()]).train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
if os.path.exists(RESTART):
    steps = max(20, int(open(RESTART).read().strip() or 0)); os.remove(RESTART)
    import shutil as _sh; _sh.rmtree(a.out / "ckpt", ignore_errors=True)
    argv = [sys.executable, sys.argv[0]] + sys.argv[1:] + ["--warm-from", AUTO, "--lr", "5e-5", "--max-steps", str(steps)]
    print("exec:", " ".join(argv[1:]), flush=True); sys.stdout.flush()
    os.execv(sys.executable, argv)

a.out.mkdir(parents=True, exist_ok=True)
def save_as(name):
    model.save_pretrained(str(a.out / name)); tok.save_pretrained(str(a.out / name)); print("adapter saved:", a.out / name, flush=True)
save_as("adapter_sft")                                   # the SFT-only model, kept for the comparison (what did KTO add?)
final = "adapter_sft"
if a.kto_bad and STOP[1] and time.time() > STOP[1] - 900:
    print("KTO: SKIPPED, not enough time left; the SFT adapter is the final one", flush=True)
elif a.kto_bad:
    # ---- stage 2: KTO on our own failed runs (train/kto.py). Same model object: no adapter reload, no second model.
    from collections import Counter
    from kto import run_kto
    bad = []
    for line in a.kto_bad.read_text().splitlines():
        r = json.loads(line); ex = build_example(r["messages"], r["tools"], render, tokenize, a.max_len)
        if ex is not None: bad.append((r.get("scenario"), ex))
    want = Counter(sc for sc, _ in bad)                  # desirable runs drawn in the same scenario mix as the failures
    pool = {}
    for line in (a.data / "train.jsonl").read_text().splitlines():
        r = json.loads(line); pool.setdefault(r.get("scenario"), []).append(r)
    rng = random.Random(7); good = []
    for sc, n in want.items():
        rows_sc = pool.get(sc, []); rng.shuffle(rows_sc)
        for r in rows_sc[: max(1, round(n * a.kto_good / max(1, len(bad))))]:
            ex = build_example(r["messages"], r["tools"], render, tokenize, a.max_len)
            if ex is not None: good.append(ex)
    print(f"KTO: {len(good)} passed runs (desirable), {len(bad)} failed runs (undesirable)", flush=True)
    model.config.use_cache = False
    res = run_kto(model, good, [ex for _, ex in bad], lr=a.kto_lr, beta=a.kto_beta, epochs=a.kto_epochs, accum=8, device="cuda",
                  log=lambda *x: print(*x, flush=True), save=lambda tag: save_as(f"adapter_{tag}"), save_every=40, deadline=STOP[1])
    print("KTO result:", res, flush=True)
    final = "adapter_final" if not res["stopped_early"] else ("adapter_kto_latest" if res["healthy_checkpoint"] else "adapter_sft")
import shutil
shutil.rmtree(a.out / "adapter", ignore_errors=True); shutil.copytree(a.out / final, a.out / "adapter")
print("FINAL adapter:", final, "->", a.out / "adapter", flush=True)
if not a.no_gguf:
    model.save_pretrained_gguf(str(a.out / "gguf"), tok, quantization_method="q4_k_m")
    print("GGUF saved under", a.out / "gguf", "(download the .gguf file)")
