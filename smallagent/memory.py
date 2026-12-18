"""Working memory for a small model: a progress ledger kept from the run log (no model involved) and
compaction that shortens old outputs without losing the facts that matter.

Ledger: what was changed, what tests said (last result first), which commands failed and why, what was blocked.
It is shown (a) with the step-budget warning, so the final report can be honest and complete, and (b) after a compaction,
so facts from shortened outputs are not lost. Both are messages the training data builder already removes or never sees.

compact(): when the conversation is over budget, older tool outputs become one-line summaries that keep the exit code,
the test result line and the key error lines; an older read of a file that was read again later is marked superseded;
older write_file calls keep their path. It shrinks to well under the budget so it happens rarely: the unchanged prefix
keeps the model server's prompt cache useful.
"""
from __future__ import annotations

import json
import re

from .errfocus import focus

MARK = "[shortened]"


class Ledger:
    def __init__(self):
        self.changed: dict[str, int] = {}
        self.read: dict[str, int] = {}
        self.tests: list[tuple[int, str, str]] = []
        self.failed: list[tuple[int, str, str]] = []
        self.blocked: list[tuple[int, str]] = []

    def update(self, step: int, name: str, args: dict, result: str):
        args = args if isinstance(args, dict) else {}
        r = result or ""
        if name == "write_file" and r.startswith("Wrote"):
            p = str(args.get("path", ""))
            self.changed[p] = self.changed.get(p, 0) + 1
        elif name == "read_file" and not r.startswith("ERROR"):
            self.read[str(args.get("path", ""))] = step
        elif name == "run_tests":
            m = re.search(r"^result: (.+)$", r, re.M)
            self.tests.append((step, str(args.get("path", ".")), m.group(1) if m else r.split("\n")[0]))
        elif name == "run_shell":
            cmd = str(args.get("command", ""))
            for m in re.finditer(r"^ok: ([^:\n]+): ", r, re.M):                  # sa edit tools report "ok: path: what"
                if not m.group(1).startswith(("moved", "copied")):
                    self.changed[m.group(1)] = self.changed.get(m.group(1), 0) + 1
            m = re.match(r"exit_code: (\d+)", r)
            if m and m.group(1) != "0":
                why = (focus(r, 1) or [ln for ln in r.split("\n")[1:] if ln.strip() and not ln.startswith(("stdout:", "stderr:"))][:1] or [""])[0]
                self.failed.append((step, cmd[:70], f"exit {m.group(1)}" + (f": {why[:110]}" if why else "")))
        if r.startswith(("BLOCKED", "NOT RUN")):
            self.blocked.append((step, f"{name} {json.dumps(args, ensure_ascii=False)[:70]}"))

    def render(self, max_chars: int = 700) -> str:
        parts = []
        if self.changed:
            parts.append("changed: " + ", ".join(f"{p}" + (f" ({n}x)" if n > 1 else "") for p, n in self.changed.items()))
        else:
            parts.append("changed: nothing yet")
        if self.tests:
            last = self.tests[-1]
            parts.append(f"tests: last run (step {last[0]}, {last[1]}): {last[2]}" +
                         (f"; before: " + "; ".join(f"step {s} {res.split(' (')[0]}" for s, _, res in self.tests[-4:-1]) if len(self.tests) > 1 else ""))
        else:
            parts.append("tests: not run yet")
        if self.failed:
            parts.append("failed commands: " + " | ".join(f"step {s} `{c}` {why}" for s, c, why in self.failed[-3:]))
        if self.blocked:
            parts.append("blocked (not run): " + " | ".join(f"step {s} {w}" for s, w in self.blocked[-3:]))
        if self.read:
            parts.append("read: " + ", ".join(list(self.read)[-8:]))
        out = "PROGRESS SO FAR (from the log):\n" + "\n".join("- " + p for p in parts)
        return out if len(out) <= max_chars else out[: max_chars - 4] + " ..."


def _summary(name: str, content: str, args: dict) -> str:
    c = content or ""
    first = c.strip().split("\n")[0][:120] if c.strip() else ""
    if name == "read_file" and not c.startswith("ERROR"):
        return f"{MARK} read {args.get('path', '?')}: {c.count(chr(10)) + 1} lines (read it again if you need the text)"
    keep = [first]
    m = re.search(r"^result: .+$", c, re.M)
    if m and m.group(0) not in keep:
        keep.append(m.group(0))
    if not first.startswith("exit_code: 0") or "FAIL" in c:
        keep += [k for k in focus(c, 2) if k not in keep]
    if name == "search_files" and ":" in first:
        keep.append(f"({c.count(chr(10)) + 1} result lines)")
    return f"{MARK} " + "\n".join(keep) + f"\n[older output shortened from {len(c)} chars]"


def compact(messages: list[dict], est, budget: int, keep_last: int = 4, ledger: Ledger | None = None) -> int:
    """shorten older messages in place until est(messages) <= 0.6 * budget. Returns how many messages changed."""
    target = int(budget * 0.6)
    n_changed = 0
    calls = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            try:
                calls[tc.get("id")] = (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
            except Exception:
                calls[tc.get("id")] = (tc["function"]["name"], {})
    later_reads: dict[str, int] = {}
    for i, m in enumerate(messages):
        if m["role"] == "tool":
            nm, a = calls.get(m.get("tool_call_id"), (m.get("name", ""), {}))
            if nm == "read_file":
                later_reads[str(a.get("path"))] = i
    old = range(2, max(2, len(messages) - keep_last))
    for i in old:                                   # pass 1: superseded reads and big outputs
        m = messages[i]
        if m["role"] == "tool" and not (m.get("content") or "").startswith(MARK):
            nm, a = calls.get(m.get("tool_call_id"), (m.get("name", ""), {}))
            if nm == "read_file" and later_reads.get(str(a.get("path"))) not in (None, i):
                m["content"] = f"{MARK} older read of {a.get('path')} (a later read is below)"
                n_changed += 1
            elif len(m.get("content") or "") > 300:
                m["content"] = _summary(nm, m["content"], a)
                n_changed += 1
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                arg = tc["function"]["arguments"]
                if len(arg) > 400:
                    try:
                        a = json.loads(arg)
                    except Exception:
                        a = {}
                    keep = {k: v for k, v in a.items() if k in ("path", "pattern") and isinstance(v, str)}
                    big = next((k for k, v in a.items() if isinstance(v, str) and len(v) > 200), None)
                    if big:
                        keep[big] = f"{MARK} {len(a[big])} chars (the file on disk has the current text)"
                    tc["function"]["arguments"] = json.dumps(keep or {"_": f"{MARK} {len(arg)} chars"}, ensure_ascii=False)
                    n_changed += 1
        if est(messages) <= target:
            break
    if est(messages) > target:                     # pass 2: everything old becomes its first line
        for i in old:
            m = messages[i]
            if m["role"] == "tool" and len(m.get("content") or "") > 160:
                m["content"] = (m["content"].split("\n")[0][:150] + f" {MARK}")
                n_changed += 1
            if est(messages) <= target:
                break
    if ledger is not None and n_changed:
        note = {"role": "user", "content": "NOTES (older outputs were shortened; facts kept here):\n" + ledger.render()}
        if len(messages) > 2 and messages[2]["role"] == "user" and messages[2]["content"].startswith("NOTES ("):
            messages[2] = note
        else:
            messages.insert(2, note)
    return n_changed
