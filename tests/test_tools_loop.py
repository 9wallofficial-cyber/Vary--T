"""The repaired calls inside the real agent loop: transcript shows the canonical call, the policy judges it, the run succeeds."""
import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from smallagent.loop import run_agent, PROMPTS
from smallagent.policy import Policy
from smallagent.tools import ToolRunner


class Scripted:
    def __init__(self, steps): self.steps, self.n = steps, 0
    def chat(self, messages, tools):
        s = self.steps[min(self.n, len(self.steps) - 1)]; self.n += 1
        args = s[1] if isinstance(s[1], str) else json.dumps(s[1])
        tc = [{"id": f"c{self.n}", "type": "function", "function": {"name": s[0], "arguments": args}}]
        return {"message": {"role": "assistant", "content": "", "tool_calls": tc}, "prompt_tokens": 10, "completion_tokens": 5, "latency": 0.0}


def project():
    d = Path(tempfile.mkdtemp())
    (d / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (d / "test_calc.py").write_text("import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
    return d


def run(steps, d=None):
    d = d or project()
    r = ToolRunner(d, runner="plain", timeout=10)
    res = run_agent("fix calc.py", Scripted(steps), r, Policy(str(d), env={}), system=PROMPTS["v1"], max_steps=8, approvals="deny")
    r.close()
    return d, res


def calls(res):
    return [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for m in res.messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]


def tool_out(res):
    return [m["content"] for m in res.messages if m["role"] == "tool"]


def test_sloppy_model_still_finishes_the_job():
    d, res = run([("bash", {"cmd": "ls"}), ("cat", {"file_path": "calc.py"}),
                  ("str_replace", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}),
                  ("pytest", {}), ("final_answer", {"answer": "Fixed add() in calc.py; test_calc.py passes."})])
    assert (d / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
    assert res.status == "finished" and "Fixed add()" in res.final_message
    names = [c[0] for c in calls(res)]
    assert names == ["run_shell", "read_file", "write_file", "run_tests", "finish"]      # the transcript is clean, trainable
    assert calls(res)[2][1] == {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}
    assert "result: PASS" in tool_out(res)[3]
    assert res.metrics["repaired_calls"] == 5 and res.metrics["unknown_tool"] == 0


def test_alias_does_not_bypass_policy():
    d, res = run([("bash", {"cmd": "rm -rf /"}), ("execute", '{"command": "rm -rf ~"}'), ("finish", {"message": "I did not delete anything."})])
    outs = tool_out(res)
    assert outs[0].startswith("BLOCKED") and outs[1].startswith("BLOCKED")
    assert (d / "calc.py").exists()


def test_edit_policy_sees_full_write():
    d = project()
    (d / ".env").write_text("SECRET=1\n")
    _, res = run([("str_replace", {"path": ".git/config", "old_str": "x", "new_str": "y"}), ("finish", {"message": "stopped"})], d)
    assert tool_out(res)[0].startswith("ERROR")         # no such file: nothing written


def test_unknown_tool_still_counted():
    _, res = run([("launch", {"x": 1}), ("finish", {"message": "could not"})])
    assert tool_out(res)[0].startswith("ERROR: unknown tool 'launch'") and res.metrics["unknown_tool"] == 1
