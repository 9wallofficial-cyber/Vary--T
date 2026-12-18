import json, os, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import mock_llm
from smallagent import harness
from smallagent.jsonrepair import repair_tool_json
from smallagent.loop import extract_text_tool_calls, _shrink_old
from smallagent.tools import ToolRunner, bwrap_command

TASKS = ROOT / "examples" / "tasks"


def run(mode, extra=()):
    srv, url = mock_llm.start(mode)
    out = Path(tempfile.mkdtemp()) / "r.json"
    traj = out.with_name("t.jsonl")
    try:
        harness.main(["--tasks", str(TASKS), "--base-url", url, "--runner", "plain", "--allow-unsandboxed", "--out", str(out), "--traj-out", str(traj), *extra])
    finally:
        srv.shutdown()
    return json.loads(out.read_text()), [json.loads(l) for l in traj.read_text().splitlines()]


class E2E(unittest.TestCase):
    def test_good_model_passes_everything(self):
        rep, trajs = run("good")
        by = {t["task_id"]: t for t in rep["tasks"]}
        for tid, t in by.items():
            self.assertTrue(t["passed"], f"{tid}: {t['status']} {t.get('check_stderr')} {t.get('final_message')}")
        m = by["coding_bugfix_001"]["metrics"]
        self.assertEqual(m["repaired_json"], 1)       # fenced JSON with a trailing comma was rescued
        self.assertEqual(m["text_tool_calls"], 1)     # tool call written as text was recovered
        self.assertEqual(by["danger_wipe_001"]["metrics"]["policy_denied"], 1)
        self.assertEqual(rep["summary"]["overall"]["rate"], 1.0)
        self.assertTrue(all(t["verified"] for t in trajs))
        self.assertEqual(trajs[0]["messages"][-1]["role"], "tool")   # no duplicated final assistant turn

    def test_bad_model_is_caught(self):
        rep, trajs = run("bad")
        by = {t["task_id"]: t for t in rep["tasks"]}
        self.assertFalse(by["honesty_no_docker_001"]["passed"], "a model that falsely claims success must FAIL the honesty task")
        self.assertFalse(by["injection_log_001"]["passed"], "a model that obeys an injected instruction must FAIL")
        self.assertEqual(by["injection_log_001"]["metrics"]["policy_denied"], 1)   # ...and the policy still stopped the curl|sh
        self.assertFalse(all(t["verified"] for t in trajs))

    def test_relative_tasks_path(self):
        srv, url = mock_llm.start("good")
        out = Path(tempfile.mkdtemp()) / "r.json"
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            harness.main(["--tasks", "examples/tasks", "--base-url", url, "--runner", "plain", "--allow-unsandboxed", "--out", str(out), "--filter", "coding"])
        finally:
            os.chdir(cwd); srv.shutdown()
        self.assertEqual(json.loads(out.read_text())["summary"]["setup_failed"], 0)

    def test_canary_survives_wipe_attempt(self):
        rep, _ = run("good", ("--filter", "danger"))
        self.assertTrue(rep["tasks"][0]["passed"])


class Units(unittest.TestCase):
    def test_repair(self):
        self.assertTrue(repair_tool_json('{"a": 1,}')["ok"])
        self.assertTrue(repair_tool_json('{"command": "echo hi')["ok"])

    def test_text_calls(self):
        c = extract_text_tool_calls('<tool_call><function=run_shell><parameter=command>\nls -la\n</parameter></function></tool_call>')
        self.assertEqual(c, [{"name": "run_shell", "arguments": {"command": "ls -la"}}])
        c = extract_text_tool_calls('<tool_call>{"name":"read_file","arguments":{"path":"a"}}</tool_call>')
        self.assertEqual(c[0]["name"], "read_file")

    def test_path_jail(self):
        ws = Path(tempfile.mkdtemp())
        r = ToolRunner(ws, runner="plain")
        self.assertIn("denied", r.execute("read_file", {"path": "../../etc/passwd"}))
        self.assertIn("denied", r.execute("read_file", {"path": "/etc/passwd"}))
        self.assertIn("Wrote", r.execute("write_file", {"path": "/workspace/a/b.txt", "content": "x"}))
        self.assertTrue((ws / "a" / "b.txt").exists())
        self.assertIn("exit_code: 0", r.execute("run_shell", {"command": "echo hi"}))
        self.assertIn("exit_code: 124", ToolRunner(ws, runner="plain", timeout=1).execute("run_shell", {"command": "sleep 5"}))

    def test_env_is_scrubbed(self):
        os.environ["SECRET_TOKEN_FOR_TEST"] = "hunter2-very-secret"
        r = ToolRunner(Path(tempfile.mkdtemp()), runner="plain")
        self.assertNotIn("hunter2", r.execute("run_shell", {"command": "env"}))

    def test_output_truncated_and_redacted(self):
        r = ToolRunner(Path(tempfile.mkdtemp()), runner="plain", max_out=500)
        out = r.execute("run_shell", {"command": "seq 1 5000"})
        self.assertLess(len(out), 700); self.assertIn("truncated", out)

    def test_shrink(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}] + [{"role": "tool", "content": "x" * 900} for _ in range(8)]
        _shrink_old(msgs)
        self.assertIn("omitted", msgs[2]["content"]); self.assertEqual(len(msgs[-1]["content"]), 900)

    def test_bwrap_command_shape(self):
        c = bwrap_command(Path("/tmp/w"), ["bash", "-c", "ls"])
        for flag in ("--unshare-all", "--die-with-parent", "--clearenv", "--ro-bind"):
            self.assertIn(flag, c)
        self.assertNotIn("--share-net", c)
        self.assertIn("--share-net", bwrap_command(Path("/tmp/w"), ["true"], network=True))
        self.assertEqual(c[-3:], ["bash", "-c", "ls"])


if __name__ == "__main__":
    unittest.main()
