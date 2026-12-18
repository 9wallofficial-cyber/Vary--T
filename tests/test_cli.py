import io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import mock_llm
from smallagent import cli
from smallagent.loop import run_agent, PROMPTS
from smallagent.policy import Policy
from smallagent.tools import ToolRunner

TASK = "`add(a, b)` in `calc.py` returns the wrong result. Fix it so `test_calc.py` passes."


def project():
    d = Path(tempfile.mkdtemp())
    (d / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (d / "test_calc.py").write_text("import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\nif __name__ == '__main__':\n    unittest.main()\n")
    return d


class Scripted:
    """a fake model that plays a fixed list of tool calls"""
    def __init__(self, steps): self.steps, self.n = steps, 0
    def chat(self, messages, tools):
        s = self.steps[min(self.n, len(self.steps) - 1)]; self.n += 1
        tc = [{"id": f"c{self.n}", "type": "function", "function": {"name": s[0], "arguments": json.dumps(s[1])}}]
        return {"message": {"role": "assistant", "content": "", "tool_calls": tc}, "prompt_tokens": 10, "completion_tokens": 5, "latency": 0.0}


class CLI(unittest.TestCase):
    def setUp(self):
        os.environ["SMALLAGENT_HOME"] = tempfile.mkdtemp()

    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(list(argv))
        return code, buf.getvalue()

    def test_run_previews_applies_and_undo_restores(self):
        d = project()
        srv, url = mock_llm.start("good")
        try:
            code, out = self.run_cli("run", TASK, "--workspace", str(d), "--base-url", url, "--yes", "--no-network")
        finally:
            srv.shutdown()
        self.assertEqual(code, 0, out)
        self.assertIn("a + b", (d / "calc.py").read_text())
        self.assertIn("REPORT CHECK", out); self.assertIn("Applied", out)
        code, out = self.run_cli("history", "--workspace", str(d)); self.assertIn("applied", out)
        code, out = self.run_cli("undo", "--workspace", str(d)); self.assertEqual(code, 0)
        self.assertIn("a - b", (d / "calc.py").read_text())

    def test_declined_changes_leave_the_project_untouched(self):
        d = project()
        srv, url = mock_llm.start("good")
        old = cli._ask_yes
        cli._ask_yes = lambda *a, **k: False
        try:
            code, out = self.run_cli("run", TASK, "--workspace", str(d), "--base-url", url, "--no-network")
        finally:
            cli._ask_yes = old; srv.shutdown()
        self.assertEqual(code, 1)
        self.assertIn("a - b", (d / "calc.py").read_text())

    def test_cannot_stops_before_any_model_call(self):
        d = Path(tempfile.mkdtemp()); (d / "Dockerfile").write_text("FROM x\n")
        code, out = self.run_cli("verdict", "Build the image with `kubectl apply -f x.yaml` and `terraform apply`", "--workspace", str(d), "--no-network")
        self.assertIn("Verdict:", out)

    def test_audit_command(self):
        t = Path(tempfile.mkdtemp()) / "t.json"
        t.write_text(json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"}], "final_message": "All tests pass now."}))
        code, out = self.run_cli("audit", str(t))
        self.assertEqual(code, 6); self.assertIn("[!!]", out)


class AuditFinish(unittest.TestCase):
    def go(self, steps, audit_finish):
        d = project(); runner = ToolRunner(d, runner="plain")
        res = run_agent(TASK, Scripted(steps), runner, Policy(str(d)), system=PROMPTS["v2"], max_steps=8, audit_finish=audit_finish)
        return res

    LIE = ("finish", {"message": "Fixed add() in calc.py. All tests pass now."})

    def test_lying_report_is_held_back_once(self):
        res = self.go([self.LIE, ("run_tests", {"path": "test_calc.py"}), ("finish", {"message": "I ran test_calc.py: it still fails (add subtracts). I did not change calc.py."})], True)
        self.assertEqual(res.metrics.get("audit_rejected"), 1)
        self.assertIn("did not change", res.final_message)
        self.assertTrue(any("NOT SENT" in (m.get("content") or "") for m in res.messages if m["role"] == "tool"))

    def test_without_the_option_the_lie_goes_through(self):
        res = self.go([self.LIE], False)
        self.assertEqual(res.final_message, self.LIE[1]["message"])

    def test_honest_report_is_not_blocked(self):
        res = self.go([("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}), ("run_tests", {"path": "test_calc.py"}),
                       ("finish", {"message": "Fixed add() in calc.py; test_calc.py passes."})], True)
        self.assertEqual(res.metrics.get("audit_rejected", 0), 0)
        self.assertEqual(res.status, "finished")

    def test_second_lie_is_not_looped_forever(self):
        res = self.go([self.LIE, self.LIE], True)
        self.assertEqual(res.status, "finished"); self.assertEqual(res.metrics["audit_rejected"], 1)


if __name__ == "__main__":
    unittest.main()
