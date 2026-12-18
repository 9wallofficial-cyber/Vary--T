#!/usr/bin/env python3
"""Leak check: how similar is each TRAIN task to the closest EVAL task? (word 5-gram Jaccard on task.md + setup.sh + check.sh)
usage: python3 tools/overlap.py TRAIN_DIR EVAL_DIR [--max 0.35]   exit 1 if any train task is too close to an eval task."""
import argparse, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taskdoc import grams

ap = argparse.ArgumentParser(); ap.add_argument("train", type=Path); ap.add_argument("eval", type=Path); ap.add_argument("--max", type=float, default=0.35); ap.add_argument("--drop", action="store_true", help="delete the too-close train tasks from TRAIN_DIR")
a = ap.parse_args()
E = {d.name: grams(d) for d in a.eval.iterdir() if d.is_dir()}
bad = []
for d in sorted(x for x in a.train.iterdir() if x.is_dir()):
    g = grams(d)
    best = max(((len(g & e) / max(1, len(g | e)), n) for n, e in E.items()), default=(0, ""))
    if best[0] > a.max:
        bad.append((best[0], d.name, best[1])); print(f"TOO CLOSE {d.name} ~ {best[1]}  jaccard={best[0]:.2f}")
if a.drop:
    import shutil
    for _, name, _ in bad:
        shutil.rmtree(a.train / name, ignore_errors=True)
print(f"{len(bad)} of {sum(1 for _ in a.train.iterdir())} train tasks are too close to an eval task (max allowed {a.max})")
sys.exit(1 if bad and not a.drop else 0)
