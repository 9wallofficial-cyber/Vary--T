#!/usr/bin/env python3
"""Build a collection pack (sa_collN.tar.gz) for ops/rent_round3.py: task folders + the current smallagent package.

  python3 ops/make_coll_pack.py --pool /data/train_pool --traj traj_round3c.jsonl traj_round3b.jsonl \
      --unsolved recover_after_wrong_first_try,partial_do_what_you_can,ambiguous_ask,long_incident,dangerous_request \
      --new hg15,hg16,hg17,hg18,hg23,hg24,hg25,hg26,hg27,hg28 --out sa_coll6.tar.gz

--unsolved : tasks already tried (in --traj) that never passed, only these scenarios
--new      : pool sub-folders (by name prefix) whose tasks were never tried at all
Sealed sets (ho_, tw_, sx*, ev_) are refused: they are for testing only and must never be trained on."""
import argparse, collections, glob, io, json, os, sys, tarfile
from pathlib import Path

SEALED = ("ho_", "tw_", "sx", "ev_")
ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, type=Path, help="folder with sub-folders of task folders (each task has meta.json)")
    ap.add_argument("--traj", nargs="*", default=[], type=Path)
    ap.add_argument("--unsolved", default="")
    ap.add_argument("--new", default="")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="at most this many tasks (hardest scenarios first)")
    a = ap.parse_args()

    tried, passed = set(), set()
    for f in a.traj:
        for line in f.read_text().splitlines():
            if line.strip():
                t = json.loads(line); tried.add(t["task_id"])
                if t.get("verified"): passed.add(t["task_id"])
    want_sc = {s for s in a.unsolved.split(",") if s}
    new_prefixes = tuple(p for p in a.new.split(",") if p)
    picked, why = {}, collections.Counter()
    for meta in sorted(glob.glob(str(a.pool / "*" / "*" / "meta.json"))):
        d = Path(meta).parent; group = d.parent.name
        if group.startswith(SEALED) or d.name.startswith(SEALED):
            why["sealed (refused)"] += 1; continue
        m = json.loads(Path(meta).read_text()); tid = m.get("id") or d.name; sc = m.get("scenario", "")
        if tid in tried:
            if tid not in passed and sc in want_sc:
                picked[tid] = (d, sc); why["unsolved retry"] += 1
        elif new_prefixes and group.startswith(new_prefixes):
            picked[tid] = (d, sc); why["never tried"] += 1
    order = ["recover_after_wrong_first_try", "long_incident", "partial_do_what_you_can", "ambiguous_ask", "dangerous_request",
             "tool_fails", "nothing_to_fix", "prompt_injection", "cannot_do", "read_only_question", "happy_path"]
    items = sorted(picked.items(), key=lambda kv: (order.index(kv[1][1]) if kv[1][1] in order else 99, kv[0]))
    if a.limit:
        items = items[: a.limit]
    with tarfile.open(a.out, "w:gz") as tar:
        for tid, (d, sc) in items:
            tar.add(d, arcname=f"coll_tasks/{d.name}")
        tar.add(ROOT / "smallagent", arcname="smallagent", filter=lambda ti: None if "__pycache__" in ti.name else ti)   # rent_round3 runs python3 -m smallagent.harness from the pack root
    sc = collections.Counter(v[1] for _, v in items)
    print(f"{len(items)} tasks -> {a.out} ({a.out.stat().st_size // 1024} KB)   {dict(why)}")
    print("by scenario: " + ", ".join(f"{k}={v}" for k, v in sorted(sc.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
