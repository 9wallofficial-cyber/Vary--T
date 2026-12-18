"""Preflight: show what the model will be trained on. Usage: python preflight.py DATA_DIR"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer
from sft_data import build_example
tok0 = AutoTokenizer.from_pretrained("unsloth/Qwen3.5-4B"); tt = getattr(tok0, "tokenizer", tok0)
render = lambda m, t, g: tt.apply_chat_template(m, tools=t, tokenize=False, add_generation_prompt=g, enable_thinking=False)
def tokenize(s):
    e = tt(s, return_offsets_mapping=True, add_special_tokens=False); return e["input_ids"], e["offset_mapping"]
rows = [json.loads(l) for l in open(Path(sys.argv[1]) / "train.jsonl")][:80]
good = 0; shown = False; lens = []
for r in rows:
    ex = build_example(r["messages"], r["tools"], render, tokenize, 6144)
    if ex is None: continue
    good += 1; lens.append(len(ex["input_ids"]))
    if not shown:
        shown = True; ids, lab = ex["input_ids"], ex["labels"]; runs = []; cur = []
        for i, l in zip(ids, lab):
            if l != -100: cur.append(i)
            elif cur: runs.append(cur); cur = []
        if cur: runs.append(cur)
        print("TRAINED PARTS of one example (each block is one assistant turn):")
        for k, run in enumerate(runs[:4]): print(f"--- turn {k+1} ---\n" + tt.decode(run)[:600])
print(f"\nexamples that build correctly: {good} of {len(rows)}; average length {sum(lens)//max(1,len(lens))} tokens")
print("OK to train" if good >= 0.9 * len(rows) else "STOP: send this whole output to Claude. Do not train yet.")
