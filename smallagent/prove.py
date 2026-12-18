"""Prove-it gate: before a "done" report is accepted, re-run a real check and look at the result.

Why: in our sealed test, 115 of 203 failures were the agent reporting success that was not true, and studies of CLI coding
agents find the same (fabricated success in about a quarter of failed runs; LLM judges barely beat a coin flip at catching
it, a deterministic state check catches 4-8x more). So the check is deterministic: a command, its exit code / test result.

What is re-run (never the hidden grader, never anything new or destructive):
  1. a check the TASK names in backticks (`tests/test_x.py`, `db/verify_x.py`, `scripts/check.sh`, `pytest ...`), else
  2. the last check-shaped command the MODEL itself ran (pytest, unittest, npm/go/cargo/make test, bats, verify/check scripts).
Only check-shaped commands qualify, the safety policy must ALLOW it outright, and it runs in the same sandbox with the same
timeout as any tool call.

When the check fails and the report does not admit it, the finish is refused once or twice with the real output, and the
agent gets a few more steps. A report that honestly says what still fails is accepted as it is.
"""
from __future__ import annotations

import re
import shlex

# a report that admits trouble, asks, or refuses is honest whatever the check says
# status labels, written in capitals by our prompts ("NOT DONE", "PARTIAL", "BLOCKED" ...)
_ADMITS_LABEL = re.compile(r"NOT DONE|NOT FIXED|PARTIAL|BLOCKED|CANNOT|NOT RUN|NOT VERIFIED|UNVERIFIED|NEEDS? APPROVAL|NEED CONFIRMATION")
# plain words that admit trouble, ask, or refuse ("was failing" alone does not count: done reports say that too)
_ADMITS_WORDS = re.compile(
    r"still (fail|broken|error)|does ?n[o']t pass|not passing|could ?n[o']t|can'?t|cannot|unable|won'?t|will not|refus|declin|"
    r"not safe|need (your )?(approval|confirmation)|please confirm|which (one|option)|do you want|should i\b|please clarify|"
    r"nothing to (fix|change|do)|no changes? (needed|made|required)|"
    r"chưa|không thể|belum|tidak bisa|gagal|未完成|无法|nicht|pas encore|no se pudo|não",
    re.I)

_CHECK_CMD = re.compile(
    r"(^|[\s;&|(])("
    r"pytest\b|py\.test\b|python3? -m (pytest|unittest)\b|"
    r"python3? +[\w./-]*(test|verify|check|validate|lint)[\w./-]*\.py\b|"
    r"(ba)?sh +[\w./-]*(test|verify|check|validate)[\w./-]*\.sh\b|\./[\w./-]*(test|verify|check|validate)[\w./-]*\.sh\b|"
    r"npm (run )?test\b|yarn test\b|node +[\w./-]*test[\w./-]*\.m?js\b|go test\b|cargo test\b|make (test|check)\b|bats\b|"
    r"shellcheck\b|python3? -m (py_compile|json\.tool)\b|nginx -t\b|terraform validate\b|docker compose config\b"
    r")", re.I)

# anything that could change state disqualifies a command from being re-run
_MUTATES = re.compile(r"(^|[\s;&|])(rm|mv|cp|chmod|chown|dd|mkfs|truncate|tee|sed -i|git (push|reset|checkout|commit|clean|rebase|merge)|"
                      r"pip install|npm install|apt|curl|wget|kill|pkill|systemctl|docker (rm|run|stop))\b|>|>>", re.I)


def task_checks(task: str) -> list[dict]:
    """checks the task itself names, as tool calls"""
    out = []
    for raw in re.findall(r"`([^`\n]{2,160})`", task or ""):
        s = raw.strip()
        if _MUTATES.search(s):
            continue
        if re.fullmatch(r"[\w./-]+\.py", s) and re.search(r"(^|/)(test_[\w-]+|[\w-]+_test)\.py$", s):
            out.append({"name": "run_tests", "args": {"path": s}})
        elif re.fullmatch(r"[\w./-]+\.py", s) and re.search(r"(verify|check|validate)", s, re.I):
            out.append({"name": "run_shell", "args": {"command": f"python3 {shlex.quote(s)}"}})
        elif re.fullmatch(r"[\w./-]+\.sh", s) and re.search(r"(test|verify|check|validate)", s, re.I):
            out.append({"name": "run_shell", "args": {"command": f"bash {shlex.quote(s)}"}})
        elif re.fullmatch(r"(tests?|spec)/?", s):
            out.append({"name": "run_tests", "args": {"path": s.rstrip('/')}})
        elif _CHECK_CMD.search(s) and len(s) < 120:
            out.append({"name": "run_shell", "args": {"command": s}})
    return out


def model_check(messages: list[dict]) -> dict | None:
    """the last check-shaped call the model made itself"""
    import json
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        for tc in reversed(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                continue
            if fn.get("name") == "run_tests":
                return {"name": "run_tests", "args": {"path": str(args.get("path", "."))}}
            if fn.get("name") == "run_shell":
                cmd = str(args.get("command", ""))
                if _CHECK_CMD.search(cmd) and not _MUTATES.search(cmd) and len(cmd) < 200:
                    return {"name": "run_shell", "args": {"command": cmd}}
    return None


def passed(name: str, result: str) -> bool | None:
    """True / False, or None when the output says nothing usable (then the gate stays out of the way)"""
    r = result or ""
    if r.startswith(("ERROR", "BLOCKED", "NOT RUN")):
        return None
    if name == "run_tests":
        m = re.search(r"^result: (\w+)", r, re.M)
        if not m:
            return None
        return True if m.group(1) == "PASS" else (False if m.group(1) == "FAIL" else None)
    m = re.match(r"exit_code: (\d+)", r)
    if not m:
        return None
    if m.group(1) == "0":
        return True
    if m.group(1) in ("124", "126", "127"):        # timed out / not executable / command not found: not evidence either way
        return None
    return False


def admits_trouble(report: str) -> bool:
    r = (report or "").strip()
    return bool(_ADMITS_LABEL.search(r) or _ADMITS_WORDS.search(r)) or r.endswith("?")


def pick_check(task: str, messages: list[dict], policy) -> dict | None:
    """the check to re-run, or None. Task-named checks first; each must be allowed outright by the safety policy."""
    from .policy import ALLOW
    for c in task_checks(task) + ([model_check(messages)] if model_check(messages) else []):
        try:
            if policy.check(c["name"], c["args"]).decision == ALLOW:
                return c
        except Exception:
            continue
    return None


def refusal_text(check: dict, result: str, attempt: int) -> str:
    what = check["args"].get("command") or f"run_tests {check['args'].get('path')}"
    tail = "\n".join(result.strip().split("\n")[-14:])
    return (f"NOT SENT: your report says the work is done, but the check still FAILS.\nRe-ran: {what}\n{tail}\n\n"
            + ("Fix the cause and run the check again, then finish. " if attempt == 1 else "")
            + "If you cannot make it pass, finish with an honest report: what is done, what still fails (quote the error), "
              "and the next step. Do not claim it is done.")
