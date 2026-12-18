"""Shared: the text of a task that matters for similarity checks (the common check.sh template is removed, otherwise every task looks alike)."""
import re
from pathlib import Path

def task_text(d: Path) -> str:
    parts = []
    for f in ("task.md", "setup.sh"):
        if (d / f).exists():
            parts.append((d / f).read_text(errors="ignore"))
    cs = d / "check.sh"
    if cs.exists():
        lines = []
        for l in cs.read_text(errors="ignore").splitlines():
            if re.match(r"\s*SYN\s*=", l):
                continue
            if "python3 - << 'PY'" in l:
                break_after = True
                continue
            lines.append(l)
        txt = "\n".join(lines)
        txt = txt.split("trace_p = Path")[0]   # drop the shared python template; keeps the state checks and the cfg line
        parts.append(txt)
    if (d / "solution/solve.sh").exists():
        parts.append((d / "solution/solve.sh").read_text(errors="ignore"))
    return "\n".join(parts)

def words(t: str):
    return re.findall(r"[\w./-]+", t.lower())

def grams(d: Path, n=5):
    w = words(task_text(d))
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
