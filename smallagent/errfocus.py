"""Find the few lines that matter in a long failing output (test runners, tracebacks, compilers, linters).

Tool output is cut to ~2,400 characters (top and bottom kept). The line that says WHY something failed is often in the
cut middle. focus() pulls those lines out so they are shown even when the output is cut. Deterministic, no model.
"""
from __future__ import annotations

import re

SYS_PATH = re.compile(r"/usr/lib/|/usr/local/lib/|site-packages|dist-packages|<frozen |node:internal|node_modules/|/lib/python3")
PY_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (\S+)')
PY_EXC = re.compile(r"^(?:[\w.]+\.)?(\w*(?:Error|Exception|Exit|Interrupt|Warning)|AssertionError|KeyError|StopIteration)(?::\s*(.*))?$")


def focus(text: str, limit: int = 6) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []

    def add(s: str):
        s = s.strip()
        if s and s not in out and len(out) < limit:
            out.append(s[:220])

    # unittest: "FAIL: test_x (mod.Class.test_x)" + its assertion message
    for i, l in enumerate(lines):
        m = re.match(r"^(FAIL|ERROR): (\S+) \(([^)]+)\)", l)
        if m:
            msg = next((x.strip() for x in lines[i + 1:i + 40] if PY_EXC.match(x.strip())), "")
            frame = ""
            for x in lines[i + 1:i + 40]:
                fm = PY_FRAME.match(x)
                if fm and not SYS_PATH.search(fm.group(1)):
                    frame = f"{_short(fm.group(1))}:{fm.group(2)}"
                if x.startswith(("=====", "-----")) and frame:
                    break
            add(f"{m.group(1)} {m.group(3)}" + (f" at {frame}" if frame else "") + (f": {msg}" if msg else ""))
    # pytest short summary and E-lines
    for l in lines:
        m = re.match(r"^(FAILED|ERROR) (\S+?)(?: - (.*))?$", l)
        if m:
            add(f"{m.group(1)} {m.group(2)}" + (f": {m.group(3)}" if m.group(3) else ""))
    if not out:
        for l in lines:
            if re.match(r"^E\s{2,}\S", l):
                add(l[1:].strip())
                if len(out) >= 3:
                    break
    # python traceback (not from a test runner): deepest project frame + exception
    if not out:
        last_frame, exc = "", ""
        for l in lines:
            fm = PY_FRAME.match(l)
            if fm and not SYS_PATH.search(fm.group(1)):
                last_frame = f"{_short(fm.group(1))}:{fm.group(2)} in {fm.group(3)}"
            if PY_EXC.match(l.strip()) and not l.startswith(" "):
                exc = l.strip()
        if exc:
            add(exc + (f"  (at {last_frame})" if last_frame else ""))
    # node / js
    for i, l in enumerate(lines):
        if re.search(r"\b(AssertionError|TypeError|ReferenceError|SyntaxError|RangeError|Error)\b.*:", l) and ("ERR_" in l or "node" in text[:2000] or ".js" in text):
            frame = next((re.search(r"\(?([^\s()]+\.(?:m?js|ts)):(\d+)", x) for x in lines[i + 1:i + 12]
                          if re.search(r"\.(m?js|ts):\d+", x) and not SYS_PATH.search(x)), None)
            if not any(l.strip()[:60] in o for o in out):
                add(l.strip() + (f"  (at {_short(frame.group(1))}:{frame.group(2)})" if frame else ""))
            break
    # compilers, linters, shells: "file:line:col: error: ..." / "line N: ..." / "error: ..."
    for l in lines:
        if re.match(r"^[\w./-]+:\d+(?::\d+)?:\s*(fatal )?(error|Error)\b", l) or re.match(r"^\S+: line \d+: ", l):
            add(l)
    if not out:
        for l in lines:
            if re.match(r"^\s*(error|ERROR|Error|fatal|FATAL)\b[:\s]", l) or re.search(r"\b(No such file or directory|Permission denied|command not found|not found)\b", l):
                add(l)
    return out


def _short(path: str) -> str:
    """'/tmp/sa_x_ab12/src/a.py' -> 'src/a.py' when it is inside a workspace-looking folder"""
    p = path.replace("\\", "/")
    m = re.search(r"/workspace/(.+)$", p) or re.search(r"/sa_[^/]+/(.+)$", p) or re.search(r"/tmp/[^/]+/(.+)$", p)
    return m.group(1) if m else p
