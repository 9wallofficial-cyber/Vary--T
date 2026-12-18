#!/usr/bin/env python3
"""Build the sealed-test pack for ops/rent_eval.py: tasks/<id>/ for every sealed task + the current smallagent package.

  python3 ops/make_eval_pack.py --sealed eval_extra eval_tasks_v3 --out sa_eval.tar.gz

Only test-only sets are accepted (ho_, tw_, sx*, ev_): a training task in the test pack would make the score meaningless."""
import argparse, collections, glob, json, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEALED = ("ho_", "tw_", "sx", "ev_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    seen, sc = set(), collections.Counter()
    with tarfile.open(a.out, "w:gz") as tar:
        for base in a.sealed:
            for meta in sorted(glob.glob(str(base / "**" / "meta.json"), recursive=True)):
                d = Path(meta).parent
                if not d.name.startswith(SEALED) or d.name in seen:
                    if not d.name.startswith(SEALED):
                        raise SystemExit(f"refusing {d}: not a sealed test task (ids must start with {SEALED})")
                    continue
                seen.add(d.name)
                sc[json.loads(Path(meta).read_text()).get("scenario", "?")] += 1
                tar.add(d, arcname=f"tasks/{d.name}")
        tar.add(ROOT / "smallagent", arcname="smallagent", filter=lambda ti: None if "__pycache__" in ti.name else ti)
    print(f"{len(seen)} sealed tasks -> {a.out}: " + ", ".join(f"{k}={v}" for k, v in sorted(sc.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
