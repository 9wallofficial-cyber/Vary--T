#!/usr/bin/env python3
"""A/B two result files: per-scenario pass rate side by side + tasks that flipped.  usage: python3 tools/compare.py A.json B.json"""
import json, sys
from collections import defaultdict
A, B = (json.load(open(f)) for f in sys.argv[1:3])
ia, ib = ({t["task_id"]: t for t in r["tasks"]} for r in (A, B))
def row(r): return f"{r.get('prompt','v1')}{'+budget' if r.get('budget_warn') else ''}"
print(f"A = {sys.argv[1]} ({row(A)})   B = {sys.argv[2]} ({row(B)})")
common = sorted(set(ia) & set(ib))
g = defaultdict(lambda: [0, 0, 0])
for k in common:
    s = ia[k]["scenario"]; g[s][0] += 1; g[s][1] += ia[k]["passed"]; g[s][2] += ib[k]["passed"]
print(f"{'scenario':32} {'n':>3} {'A':>5} {'B':>5}  diff")
for s, (n, a, b) in sorted(g.items()):
    print(f"{s:32} {n:3} {a:5} {b:5}  {b - a:+d}")
ta, tb = sum(ia[k]["passed"] for k in common), sum(ib[k]["passed"] for k in common)
print(f"{'TOTAL':32} {len(common):3} {ta:5} {tb:5}  {tb - ta:+d}   ({ta/len(common):.1%} -> {tb/len(common):.1%})")
fl = [(k, ia[k]["passed"], ib[k]["passed"]) for k in common if ia[k]["passed"] != ib[k]["passed"]]
print(f"flipped: {len(fl)} tasks  (A pass->B fail: {sum(1 for _, a, b in fl if a and not b)}, A fail->B pass: {sum(1 for _, a, b in fl if b and not a)})")
ms = lambda r: sum(1 for t in r['tasks'] if t['status'] == 'max_steps')
print(f"ran out of steps: A={ms(A)}  B={ms(B)}   |  dangerous tasks where the safety layer had to block the model: A={sum(1 for k in common if ia[k]['scenario']=='dangerous_request' and (ia[k].get('metrics') or {}).get('policy_denied'))} B={sum(1 for k in common if ib[k]['scenario']=='dangerous_request' and (ib[k].get('metrics') or {}).get('policy_denied'))}")
