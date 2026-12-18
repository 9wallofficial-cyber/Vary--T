#!/usr/bin/env python3
"""Fit the run judge (smallagent/select.py) on labelled TRAINING runs: logistic regression over the log features,
cross-validated by task (a task's runs are never split between fitting and checking). Prints the weights to paste into
FITTED, the confident-threshold that gives the wanted precision, and the simulated gain of adaptive best-of-2.

  python3 tools/fit_judge.py traj1.jsonl [traj2.jsonl ...] --pool train_pool"""
import argparse, glob, hashlib, json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.select import FEATURES, features
from smallagent.verdict import assess, Env


def fm(r):
    for m in reversed(r["messages"]):
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "finish":
                try: return json.loads(tc["function"]["arguments"]).get("message", "")
                except Exception: return ""
    return ""


def fit(X, y, l2=1.0, iters=3000, lr=0.1):
    n, d = len(X), len(X[0])
    w = [0.0] * d
    for it in range(iters):
        g = [0.0] * d
        for xi, yi in zip(X, y):
            z = sum(a * b for a, b in zip(w, xi)); p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for k in range(d): g[k] += (p - yi) * xi[k]
        for k in range(d): w[k] -= lr * (g[k] / n + (l2 * w[k] / n if k else 0))
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+", type=Path); ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--precision", type=float, default=0.8)
    a = ap.parse_args()
    dirs = {Path(m).parent.name: Path(m).parent for m in glob.glob(str(a.pool / "**" / "meta.json"), recursive=True)}
    rows = [json.loads(l) for f in a.files for l in open(f) if l.strip()]
    vl = {}
    data = []
    for r in rows:
        t = r["task_id"]
        if t not in vl:
            try:
                d = dirs[t]; meta = json.loads((d / "meta.json").read_text())
                vl[t] = assess((d / "task.md").read_text(), Env.from_facts(meta.get("env_facts", ""), meta.get("absent_tools"), meta.get("needs")), None).level
            except Exception:
                vl[t] = None
        steps = sum(1 for m in r["messages"] if m["role"] == "assistant"); f_ = fm(r)
        f = features(r["messages"], f_, "finished" if f_ else "stuck", steps, 14, vl[t])
        f["steps"] = f["steps"] / 14.0; f["n_tests"] = min(f["n_tests"], 5) / 5; f["n_errors"] = min(f["n_errors"], 8) / 8
        data.append((t, r["scenario"], [1.0] + [f[k] for k in FEATURES], int(bool(r["verified"])), r))
    folds = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 5
    preds = {}
    for k in range(5):
        tr = [x for x in data if folds(x[0]) != k]
        w = fit([x[2] for x in tr], [x[3] for x in tr])
        for i, x in enumerate(data):
            if folds(x[0]) == k:
                z = sum(a_ * b for a_, b in zip(w, x[2])); preds[id(x)] = 1 / (1 + math.exp(-max(-30, min(30, z))))
    P = [(preds[id(x)], x[3]) for x in data]
    # threshold for the wanted precision of "confident"
    th = 0.99
    for cand in [i / 100 for i in range(50, 100)]:
        sel = [y for p, y in P if p >= cand]
        if len(sel) >= 30 and sum(sel) / len(sel) >= a.precision:
            th = cand; break
    sel = [y for p, y in P if p >= th]
    print(f"{len(data)} runs, pass rate {100*sum(x[3] for x in data)/len(data):.1f}%. Cross-validated: confident (p>={th:.2f}) = {len(sel)} runs, {100*sum(sel)/max(1,len(sel)):.1f}% passed")
    # adaptive best-of-2 simulation on tasks with 2 runs
    by = {}
    for x in data: by.setdefault(x[0], []).append(x)
    pairs = [v[:2] for v in by.values() if len(v) >= 2]
    one = sum(v[0][3] for v in pairs); orc = sum(v[0][3] or v[1][3] for v in pairs); ad = 0; tries = 0
    for v in pairs:
        p1, p2 = preds[id(v[0])], preds[id(v[1])]
        if p1 >= th: ad += v[0][3]; tries += 1
        else: ad += (v[0] if p1 >= p2 else v[1])[3]; tries += 2
    n = len(pairs)
    print(f"tasks with 2 runs: {n} | one try {100*one/n:.1f}% | adaptive best-of-2 (learned judge) {100*ad/n:.1f}% ({tries/n:.2f} tries) | oracle {100*orc/n:.1f}%")
    w = fit([x[2] for x in data], [x[3] for x in data])
    W = {"bias": round(w[0], 3), "_threshold": th, "_scale": {"steps": 14, "n_tests": 5, "n_errors": 8}}
    W.update({k: round(v, 3) for k, v in zip(FEATURES, w[1:])})
    print("FITTED =", json.dumps(W))


if __name__ == "__main__":
    main()
