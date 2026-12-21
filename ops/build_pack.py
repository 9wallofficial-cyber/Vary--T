#!/usr/bin/env python3
"""Build the one zip that every GPU script in ops/ expects, straight from this repository.

    python3 ops/build_pack.py                 # -> dist/vary_t_pack.zip
    python3 ops/build_pack.py --out my.zip

The zip holds: the agent (smallagent/), training (train/), data tools (tools/), GPU scripts (ops/),
prev_eval/ (earlier sealed-test results, so new runs are compared on the same tasks),
traj_old/ (round 1-3 trajectories), pool.tar.gz (training tasks) and sa_eval.tar.gz (the 721 sealed tasks + agent code).

Unzip it on the GPU machine to the folder the script you run expects:
    ops/all_in_one.py -> /work/aio      ops/eval_box.py -> /work/ep      ops/ten_hours.py -> /work/tp
"""
import argparse, shutil, subprocess, sys, tarfile, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "vary_t_pack.zip")
    ap.add_argument("--results", type=Path, default=DATA / "results" / "sealed_2026-12-18", help="folder of earlier sealed-test result files")
    ap.add_argument("--no-results", action="store_true", help="do not ship earlier results (use with --sealed-dir: old results are on other tasks)")
    ap.add_argument("--sealed-dir", type=Path, help="a folder of task folders to use as the sealed test instead of the published 721 (keep it private)")
    ap.add_argument("--pool-add", type=Path, action="append", default=[], help="a folder of extra training task folders to add to the pool (repeatable)")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if a.sealed_dir:
            shutil.copytree(a.sealed_dir, tmp / "sealed" / "tasks")
        else:
            with tarfile.open(DATA / "sealed_eval_tasks.tar.gz") as t:
                t.extractall(tmp / "sealed")
        # the sealed pack is rebuilt every time, so it always carries the agent code of THIS checkout
        r = subprocess.run([sys.executable, str(ROOT / "ops" / "make_eval_pack.py"), "--sealed", str(tmp / "sealed" / "tasks"), "--out", str(tmp / "sa_eval.tar.gz")],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr or r.stdout)
        print(r.stdout.strip())
        with tarfile.open(DATA / "trajectories_rounds1-3.tar.gz") as t:
            t.extractall(tmp)                                   # -> tmp/traj_old/*.jsonl
        skip = lambda p: "__pycache__" in p.parts or p.suffix == ".pyc"
        with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
            for d in ("smallagent", "train", "tools", "ops"):
                for p in sorted((ROOT / d).rglob("*")):
                    if p.is_file() and not skip(p):
                        z.write(p, str(p.relative_to(ROOT)))
            for p in ([] if a.no_results else sorted(a.results.glob("*.json"))):
                z.write(p, f"prev_eval/{p.name}")
            for p in sorted((tmp / "traj_old").glob("*.jsonl")):
                z.write(p, f"traj_old/{p.name}")
            if a.pool_add:
                with tarfile.open(DATA / "train_pool_tasks.tar.gz") as t:
                    t.extractall(tmp / "pool")
                for i, d in enumerate(a.pool_add):
                    shutil.copytree(d, tmp / "pool" / f"added_{i}")
                with tarfile.open(tmp / "pool.tar.gz", "w:gz") as t:
                    for x in sorted((tmp / "pool").iterdir()):
                        t.add(x, arcname=x.name)
                z.write(tmp / "pool.tar.gz", "pool.tar.gz")
            else:
                z.write(DATA / "train_pool_tasks.tar.gz", "pool.tar.gz")
            z.write(tmp / "sa_eval.tar.gz", "sa_eval.tar.gz")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
