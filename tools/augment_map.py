#!/usr/bin/env python3
"""Add the REPO MAP to existing training rows, so the model learns with the map present (no new collection needed).

For each row whose task folder is available: rebuild the workspace with setup.sh, compute repo_map(task), append it to
the system message exactly where the harness puts it (after the ENVIRONMENT block). Only a share of rows get it
(--share, by a stable hash), so the model also keeps working without it. Rows with no map (tiny projects) are unchanged.

  python3 tools/augment_map.py IN.jsonl OUT.jsonl --pool train_pool --share 0.5
"""
import argparse, glob, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.retrieval import repo_map
from smallagent.tools import clean_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--pool", type=Path, nargs="+", required=True)
    ap.add_argument("--share", type=float, default=0.5)
    a = ap.parse_args()
    dirs = {}
    for p in a.pool:
        for m in glob.glob(str(p / "**" / "meta.json"), recursive=True):
            dirs.setdefault(Path(m).parent.name, Path(m).parent)
    rows = [json.loads(l) for l in a.inp.read_text().splitlines() if l.strip()]
    cache, n_aug, n_tiny, n_missing = {}, 0, 0, 0
    for r in rows:
        if int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 >= a.share * 1000:
            continue
        d = dirs.get(r["task_id"])
        if d is None:
            n_missing += 1
            continue
        if r["task_id"] not in cache:
            ws = Path(tempfile.mkdtemp(prefix="aug_"))
            try:
                ok = subprocess.run(["bash", str(d / "setup.sh")], cwd=ws, env=clean_env(ws), capture_output=True, timeout=60).returncode == 0
                task = next(m["content"] for m in r["messages"] if m["role"] == "user")
                cache[r["task_id"]] = repo_map(task, ws, cache=False) if ok else ""
            except Exception:
                cache[r["task_id"]] = ""
            finally:
                shutil.rmtree(ws, ignore_errors=True)
        mp = cache[r["task_id"]]
        if not mp:
            n_tiny += 1
            continue
        sysm = r["messages"][0]
        if "REPO MAP (" not in sysm["content"]:
            sysm["content"] = sysm["content"] + "\n" + mp
            n_aug += 1
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{a.inp.name}: {len(rows)} rows, {n_aug} got a repo map, {n_tiny} chosen but too small for a map, {n_missing} task folder not found")


if __name__ == "__main__":
    main()
