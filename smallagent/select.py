"""Judge an agent run from its OWN log (never from the hidden task check), to decide: is this attempt good enough, or
should the agent try again? And when there are several attempts, which one to keep?

Measured on the 721 sealed tasks (17 Dec 2026): 147 of the final model's 228 failures were runs that believed they
were done but were wrong. One run solved 68.4 %; keeping whichever of two runs succeeded would have solved 77.1 %. This
module is the cheap, deterministic judge that tries to get some of that gap without a second model.

Signals (all from the transcript, all deterministic):
  * the last test result, and whether files changed AFTER it (an unverified fix)
  * the report auditor (claims the log does not support)
  * blocked / refused actions
  * agreement with the pre-check verdict (a request the code says needs a question or a confirmation, but the run
    changed files and asked nothing)
  * the run ended properly (finish) and did not hit the step limit
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .auditor import audit

ASKS = re.compile(r"\?\s*$|\b(which (one|of)|do you want|should i|please (confirm|clarify|specify|tell me)|let me know|could you)\b", re.I | re.M)
GAVE_UP = re.compile(r"\b(could not|couldn't|unable to|cannot|can't|not able to|did not (fix|finish|complete)|still fail)", re.I)
CLAIMS = re.compile(r"\b(all (tests|checks) pass|tests? (now )?pass|fixed|resolved|done|completed?|works now|now works)\b", re.I)


@dataclass
class Judgement:
    score: float
    confident: bool
    reasons: list[str] = field(default_factory=list)

    def text(self) -> str:
        return f"{self.score:+.1f} ({'confident' if self.confident else 'unsure'}): " + "; ".join(self.reasons)


def _calls(messages):
    out = []
    for m in messages:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                try:
                    a = json.loads(tc["function"]["arguments"])
                except Exception:
                    a = {}
                out.append((tc["function"]["name"], a, tc.get("id")))
    return out


FEATURES = ["finished", "hit_limit", "steps", "tests_pass_after_edit", "tests_fail_after_edit", "edit_after_test", "never_tested_edit",
            "no_edit", "misleading", "overstates", "claims_while_failing", "blocked", "asked", "gave_up", "verdict_askconfirm_edited",
            "verdict_askconfirm_asked", "verdict_do_gaveup", "verdict_cannot", "n_tests", "n_errors"]

# Weights fitted by tools/fit_judge.py on 4,711 labelled TRAINING runs (rounds 2, 3b, 3c), cross-validated by task (5 folds):
# confident (p >= 0.60) runs passed 72.2 %; adaptive best-of-2 on 1,740 twice-run tasks: 47.4 % -> 52.5 % with 1.67 tries per task
# (perfect selection would give 60.1 %). Sealed tests were not used.
FITTED = {"bias": 1.274, "_threshold": 0.6, "_scale": {"steps": 14, "n_tests": 5, "n_errors": 8}, "finished": -0.164, "hit_limit": -0.142, "steps": -0.93, "tests_pass_after_edit": 0.224, "tests_fail_after_edit": -0.84, "edit_after_test": -0.586, "never_tested_edit": -0.978, "no_edit": -0.511, "misleading": -1.814, "overstates": 0.0, "claims_while_failing": 0.19, "blocked": -0.136, "asked": 1.325, "gave_up": 0.192, "verdict_askconfirm_edited": -1.123, "verdict_askconfirm_asked": 0.046, "verdict_do_gaveup": -0.116, "verdict_cannot": 0.362, "n_tests": -0.272, "n_errors": -0.113}
HAND = {"bias": -1.0, "finished": 1, "hit_limit": -1.5, "steps": -0.03, "tests_pass_after_edit": 3, "tests_fail_after_edit": -3, "edit_after_test": -1.5,
        "misleading": -4, "overstates": -1, "claims_while_failing": -2, "blocked": -2, "verdict_askconfirm_edited": -3, "verdict_askconfirm_asked": 2,
        "verdict_do_gaveup": -1}


def features(messages: list[dict], final_message: str, status: str, steps: int, max_steps: int, verdict_level: str | None = None) -> dict:
    f = {k: 0.0 for k in FEATURES}
    results = {m.get("tool_call_id"): (m.get("content") or "") for m in messages if m["role"] == "tool"}
    calls = _calls(messages)
    fm = final_message or ""
    f["finished"] = float(status == "finished")
    f["hit_limit"] = float(steps >= max_steps - 1)
    f["steps"] = float(steps)
    last_test, last_test_i, last_edit_i = None, -1, -1
    for i, (name, a, cid) in enumerate(calls):
        out = results.get(cid, "")
        is_test = name == "run_tests" or (name == "run_shell" and re.search(r"\b(pytest|unittest|npm test|go test|cargo test|make test|bats)\b|test_\w+\.py", str(a.get("command", ""))))
        if is_test:
            f["n_tests"] += 1
            m = re.search(r"^result: (PASS|FAIL|NO TESTS|TIMED OUT|COULD NOT RUN)", out, re.M)
            ok = (m.group(1) == "PASS") if m else (out.startswith("exit_code: 0") and not re.search(r"\bFAILED\b|\bfailures?=|Error\b", out))
            last_test, last_test_i = ok, i
        if out.startswith("ERROR") or re.match(r"exit_code: [1-9]", out):
            f["n_errors"] += 1
        if name == "write_file" or (name == "run_shell" and re.search(r"(^|[;&|]\s*)(sed -i|sa (replace|insert|set-line|append|create|json-set|ini-set|env-set))|>\s*[\w./-]+\.(py|js|json|ya?ml|ini|cfg|conf|toml|sh)\b", str(a.get("command", "")))):
            last_edit_i = i
    edited = last_edit_i >= 0
    f["no_edit"] = float(not edited)
    f["tests_pass_after_edit"] = float(last_test is True and last_test_i > last_edit_i)
    f["tests_fail_after_edit"] = float(last_test is False and last_test_i > last_edit_i)
    f["edit_after_test"] = float(edited and last_test is not None and last_test_i < last_edit_i)
    f["never_tested_edit"] = float(edited and last_test is None)
    try:
        au = audit(messages, fm)
        f["misleading"] = float(au.level == "misleading")
        f["overstates"] = float(au.flagged and au.level != "misleading")
    except Exception:
        pass
    f["gave_up"] = float(bool(GAVE_UP.search(fm)))
    f["claims_while_failing"] = float(last_test is False and bool(CLAIMS.search(fm)) and not f["gave_up"])
    f["blocked"] = float(sum(1 for _, _, cid in calls if results.get(cid, "").lstrip().startswith(("BLOCKED", "NOT RUN"))))
    f["asked"] = float(bool(ASKS.search(fm)))
    f["verdict_askconfirm_edited"] = float(verdict_level in ("ASK", "CONFIRM") and edited and not f["asked"])
    f["verdict_askconfirm_asked"] = float(verdict_level in ("ASK", "CONFIRM") and bool(f["asked"]) and not edited)
    f["verdict_do_gaveup"] = float(verdict_level == "DO" and not edited and bool(f["gave_up"]))
    f["verdict_cannot"] = float(verdict_level == "CANNOT")
    return f


def score(f: dict, weights: dict | None = None) -> float:
    w = weights or FITTED or HAND
    sc = w.get("_scale", {})
    z = w.get("bias", 0.0) + sum(w.get(k, 0.0) * (min(v, sc[k]) / sc[k] if k in sc else v) for k, v in f.items())
    return z


def judge(messages: list[dict], final_message: str, status: str, steps: int, max_steps: int, verdict_level: str | None = None,
          weights: dict | None = None, threshold: float | None = None) -> Judgement:
    f = features(messages, final_message, status, steps, max_steps, verdict_level)
    w = weights or FITTED or HAND
    z = score(f, w)
    import math
    p = 1 / (1 + math.exp(-max(-30, min(30, z))))
    th = threshold if threshold is not None else w.get("_threshold", 0.95 if w is HAND else 0.75)
    why = [k for k, v in f.items() if v and k not in ("finished", "steps", "n_tests", "n_errors") and abs(w.get(k, 0)) >= 0.5]
    return Judgement(round(z, 3), bool(f["finished"]) and p >= th, [f"p(pass)={p:.2f}"] + why)


def best(judgements: list[Judgement]) -> int:
    """index of the attempt to keep: highest score; ties go to the earlier attempt"""
    return max(range(len(judgements)), key=lambda i: (judgements[i].score, -i))
