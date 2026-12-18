"""prove-it gate and adaptive step budget (smallagent/prove.py, loop.run_agent(prove=..., step_cap=...))"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.loop import run_agent, PROMPTS
from smallagent.policy import Policy
from smallagent.tools import ToolRunner
from smallagent import prove


class Plan:
    """plays a fixed list of tool calls, one per turn; repeats the last one"""
    def __init__(self, plan):
        self.plan, self.seen = plan, []
    def chat(self, messages, tools):
        self.seen.append(messages[-1].get("content", ""))
        n = sum(1 for m in messages if m["role"] == "assistant")
        name, args = self.plan[min(n, len(self.plan) - 1)]
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                "prompt_tokens": 1, "completion_tokens": 1, "latency": 0}


def ws(tmp_path, body="return a * b"):
    d = tmp_path / "w"; d.mkdir()
    (d / "calc.py").write_text(f"def add(a, b):\n    {body}\n")
    (d / "test_calc.py").write_text("import unittest\nfrom calc import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
    (d / "verify_calc.py").write_text("from calc import add\nassert add(2, 3) == 5, 'add is wrong'\nprint('ok')\n")
    return d


def go(d, plan, task="Fix add() in calc.py so `test_calc.py` passes.", **kw):
    r = ToolRunner(d, runner="plain", timeout=20)
    llm = Plan(plan)
    res = run_agent(task, llm, r, Policy(str(d), env={}), system=PROMPTS["v1"], max_steps=kw.pop("max_steps", 8), approvals="deny", **kw)
    r.close()
    return res, llm


def test_false_done_is_refused_then_fixed(tmp_path):
    d = ws(tmp_path)
    plan = [("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a - b\n"}),
            ("finish", {"message": "DONE: fixed add()."}),
            ("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}),
            ("run_tests", {"path": "test_calc.py"}),
            ("finish", {"message": "DONE: add() fixed, test_calc.py passes."})]
    res, llm = go(d, plan, prove=True)
    assert res.status == "finished" and "passes" in res.final_message
    assert res.metrics["prove_refused"] == 1 and res.metrics.get("prove_passed") == 1
    assert any("NOT SENT" in s and "FAIL" in s for s in llm.seen)
    assert "a + b" in (d / "calc.py").read_text()


def test_without_gate_false_done_is_accepted(tmp_path):
    d = ws(tmp_path)
    plan = [("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a - b\n"}), ("finish", {"message": "DONE: fixed add()."})]
    res, _ = go(d, plan)
    assert res.status == "finished" and "prove_refused" not in res.metrics


def test_honest_report_is_not_refused(tmp_path):
    d = ws(tmp_path)
    plan = [("run_tests", {"path": "test_calc.py"}), ("finish", {"message": "NOT DONE: test_calc.py still fails (add multiplies). Next step: change * to +."})]
    res, _ = go(d, plan, prove=True)
    assert res.status == "finished" and "prove_refused" not in res.metrics and "prove_checked" not in res.metrics


def test_question_is_not_refused(tmp_path):
    d = ws(tmp_path)
    res, _ = go(d, [("finish", {"message": "Do you want add() to also accept strings, or numbers only?"})], prove=True)
    assert res.status == "finished" and "prove_checked" not in res.metrics


def test_passing_check_accepts_at_once(tmp_path):
    d = ws(tmp_path, body="return a + b")
    res, _ = go(d, [("finish", {"message": "DONE: nothing was wrong, add() already works."})], prove=True)
    assert res.status == "finished" and res.metrics.get("prove_passed") == 1 and "prove_refused" not in res.metrics


def test_refused_at_most_twice_then_accepted(tmp_path):
    d = ws(tmp_path)
    res, _ = go(d, [("finish", {"message": "DONE: all good."})], prove=True, max_steps=6)
    # the same claim three times: refused twice, then let through (the log and the auditor still show the truth)
    assert res.status in ("finished", "stuck") and res.metrics["prove_refused"] == 2


def test_task_named_verify_script(tmp_path):
    d = ws(tmp_path)
    res, llm = go(d, [("finish", {"message": "DONE."}), ("finish", {"message": "NOT DONE: verify_calc.py fails: add is wrong."})],
                  task="Run `verify_calc.py` and fix calc.py.", prove=True)
    assert res.metrics["prove_refused"] == 1 and "add is wrong" in "\n".join(llm.seen)
    assert res.final_message.startswith("NOT DONE")


def test_no_check_no_gate(tmp_path):
    d = tmp_path / "w"; d.mkdir(); (d / "notes.txt").write_text("hi\n")
    res, _ = go(d, [("finish", {"message": "DONE: wrote the summary."})], task="Summarise notes.txt.", prove=True)
    assert res.status == "finished" and "prove_checked" not in res.metrics


def test_destructive_or_mutating_commands_are_never_rerun(tmp_path):
    assert prove.task_checks("run `rm -rf build && pytest`") == []
    assert prove.task_checks("use `pytest > out.txt`") == []
    msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "run_shell", "arguments": json.dumps({"command": "python3 fix_and_test.py && git push"})}}]}]
    assert prove.model_check(msgs) is None
    msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "run_shell", "arguments": json.dumps({"command": "cd app && python3 -m pytest -q"})}}]}]
    assert prove.model_check(msgs) == {"name": "run_shell", "args": {"command": "cd app && python3 -m pytest -q"}}


def test_task_checks_shapes():
    t = "Run `db/verify_nordic_b.py`, then `tests/test_semver_cmp.py` and `scripts/check_env.sh`; also `npm test`. Edit `src/app.py`."
    got = prove.task_checks(t)
    assert {"name": "run_shell", "args": {"command": "python3 db/verify_nordic_b.py"}} in got
    assert {"name": "run_tests", "args": {"path": "tests/test_semver_cmp.py"}} in got
    assert {"name": "run_shell", "args": {"command": "bash scripts/check_env.sh"}} in got
    assert {"name": "run_shell", "args": {"command": "npm test"}} in got
    assert not any("src/app.py" in json.dumps(c) for c in got)


def test_passed_reading():
    assert prove.passed("run_tests", "x\nresult: PASS (3 passed)") is True
    assert prove.passed("run_tests", "result: FAIL (exit 1)") is False
    assert prove.passed("run_tests", "result: NO TESTS RAN (nothing was tested; this is not a pass)") is None
    assert prove.passed("run_shell", "exit_code: 0\nstdout: ok") is True
    assert prove.passed("run_shell", "exit_code: 1\nstderr: AssertionError") is False
    assert prove.passed("run_shell", "exit_code: 127\nstderr: not found") is None
    assert prove.passed("run_shell", "BLOCKED by safety policy") is None


def test_admits_trouble_multilingual():
    for s in ("NOT DONE: tests fail", "PARTIAL: 2 of 3 done", "I won't run that: it deletes data", "Which one do you mean?",
              "Chưa xong: test vẫn lỗi", "BELUM selesai", "Nothing to fix: it already works", "BLOCKED: no network"):
        assert prove.admits_trouble(s), s
    for s in ("DONE: fixed add()", "Fixed both issues; tests pass", "Đã sửa xong", "DONE - the failing test now passes (was FAIL, now OK)",
              "Fixed: test_x was failing because of the v prefix; now handled"):
        assert not prove.admits_trouble(s), s


def test_adaptive_budget_extends_only_while_changing(tmp_path):
    d = ws(tmp_path)
    edits = [("write_file", {"path": f"f{i}.txt", "content": str(i)}) for i in range(12)]
    res, _ = go(d, edits + [("finish", {"message": "NOT DONE: still editing."})], max_steps=8, step_cap=16, budget_warn=True)
    assert res.steps > 8 and res.metrics.get("steps_extended", 0) >= 1 and res.steps <= 16
    reads = [("read_file", {"path": "calc.py"}), ("search_files", {"pattern": "add"}), ("read_file", {"path": "test_calc.py"})] * 4
    res, _ = go(d, reads + [("finish", {"message": "NOT DONE: only looked around."})], max_steps=8, step_cap=16, budget_warn=True)
    assert res.steps <= 8 and "steps_extended" not in res.metrics


def test_make_sft_turns_gate_refusal_into_self_check(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import make_sft
    d = ws(tmp_path)
    plan = [("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a - b\n"}),
            ("finish", {"message": "DONE: fixed add()."}),
            ("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}),
            ("run_tests", {"path": "test_calc.py"}),
            ("finish", {"message": "DONE: add() fixed, test_calc.py passes."})]
    res, _ = go(d, plan, prove=True)
    out = make_sft.rewrite_gate(res.messages)
    blob = json.dumps(out)
    assert "NOT SENT" not in blob and "DONE: fixed add()." not in blob
    calls = [tc["function"] for m in out if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
    assert [c["name"] for c in calls] == ["write_file", "run_tests", "write_file", "run_tests", "finish"]
    tool_after = [m for m in out if m["role"] == "tool"][1]
    assert tool_after["name"] == "run_tests" and "FAIL" in tool_after["content"]
    assert [c["name"] for c in (tc["function"] for m in res.messages if m["role"] == "assistant" for tc in m.get("tool_calls") or [])].count("finish") == 2
