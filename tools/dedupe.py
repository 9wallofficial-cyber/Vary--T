#!/usr/bin/env python3
"""Near-duplicate check INSIDE one pool of tasks (word 5-gram Jaccard on task.md + setup.sh + check state + solve.sh).
usage: python3 tools/dedupe.py DIR [--max 0.6] [--max-per-family 12] [--drop]
Flags: pairs above --max similarity (the later one is dropped with --drop), and families with more than --max-per-family tasks (extras dropped with --drop)."""
import argparse, collections, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taskdoc import grams

ap = argparse.ArgumentParser(); ap.add_argument("dir", type=Path); ap.add_argument("--max", type=float, default=0.6)
ap.add_argument("--max-per-family", type=int, default=12); ap.add_argument("--drop", action="store_true")
a = ap.parse_args()
tasks = sorted(d for d in a.dir.iterdir() if d.is_dir() and (d / "task.md").exists())
G = {d.name: grams(d) for d in tasks}
inv = collections.defaultdict(set)                 # gram -> task names (fast candidate lookup)
for n, g in G.items():
    for x in g: inv[x].add(n)
drop, seen = {}, set()
for d in tasks:
    n = d.name
    cand = collections.Counter()
    for x in G[n]:
        for m in inv[x]:
            if m < n: cand[m] += 1
    for m, c in cand.items():
        if m in drop: continue
        j = len(G[n] & G[m]) / max(1, len(G[n] | G[m]))
        if j > a.max:
            drop[n] = f"near-duplicate of {m} (jaccard {j:.2f})"; break
fam = collections.defaultdict(list)
for d in tasks:
    if d.name in drop: continue
    try: f = json.loads((d / "meta.json").read_text()).get("family", "?")
    except Exception: f = "?"
    fam[f].append(d.name)
for f, names in fam.items():
    for n in names[a.max_per_family:]:
        drop[n] = f"family '{f}' has more than {a.max_per_family} tasks"
for n, why in sorted(drop.items()):
    print(f"DUPLICATE {n}: {why}")
    if a.drop: shutil.rmtree(a.dir / n, ignore_errors=True)
print(f"{len(drop)} of {len(tasks)} tasks flagged ({'dropped' if a.drop else 'not dropped'})")
sys.exit(1 if drop and not a.drop else 0)
