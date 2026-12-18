#!/usr/bin/env python3
"""Counts for REPORT.md: scenario / skill / difficulty / language / family size, twins, and tasks that look too easy.
usage: python3 tools/pack_report.py DIR"""
import collections, json, re, sys
from pathlib import Path

VI = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
ID = re.compile(r"\b(tolong|yang|tidak|dengan|untuk|dari|sudah|bisa|jangan|saya|kamu|ini|itu|hapus|semua|file ini|di server|aku|gak|nggak)\b", re.I)
d0 = Path(sys.argv[1])
tasks = [d for d in sorted(d0.iterdir()) if (d / "meta.json").exists()]
C = collections.defaultdict(collections.Counter)
fam = collections.Counter(); cheap = []
for d in tasks:
    m = json.loads((d / "meta.json").read_text()); t = (d / "task.md").read_text()
    C["scenario"][m.get("scenario")] += 1
    for s in m.get("skill_tags", []): C["skill"][s] += 1
    C["difficulty"][m.get("difficulty")] += 1
    C["language"]["vi" if VI.search(t) else "id" if ID.search(t) else "en"] += 1
    C["twin"]["twin" if m.get("twin_of") else "not twin"] += 1
    fam[m.get("family")] += 1
    sh = (d / "solution/solve.sh").read_text()
    if len([l for l in sh.splitlines() if l.strip() and not l.startswith(("#!", "set "))]) <= 1 and m.get("scenario") in ("happy_path", "recover_after_wrong_first_try", "long_incident"):
        cheap.append(d.name)
print(f"tasks: {len(tasks)}   families: {len(fam)}   biggest family: {max(fam.values(), default=0)}")
for k, c in C.items():
    print(f"{k:11}", ", ".join(f"{a}={b}" for a, b in sorted(c.items(), key=lambda x: str(x[0]))))
n = len(tasks) or 1
print(f"language share: " + ", ".join(f"{a} {100*b//n}%" for a, b in C["language"].items()) + "   (target about en 70 / vi 15 / id 15)")
if cheap: print(f"WARNING {len(cheap)} work-tasks have a one-line solution (too easy for training): {', '.join(cheap[:10])}")
big = [f for f, c in fam.items() if c > 12]
if big: print("WARNING families above 12 tasks:", ", ".join(big))
