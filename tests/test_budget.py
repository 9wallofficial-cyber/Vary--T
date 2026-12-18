"""A model that wanders forever must end with an honest finish() when --budget-warn is on, and with nothing when it is off."""
import json, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.llm import LLM
from smallagent.loop import PROMPTS, run_agent
from smallagent.policy import Policy
from smallagent.tools import ToolRunner


def wanderer():
    seen = {"tools": [], "n": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            names = [t["function"]["name"] for t in body.get("tools", [])]
            seen["tools"].append(names); seen["n"] += 1
            if names == ["finish"]:
                call = {"name": "finish", "arguments": json.dumps({"message": "Not done: I kept exploring and found no config. Blocked: unclear which file. Next: tell me the path."})}
            else:
                call = {"name": "run_shell", "arguments": json.dumps({"command": f"echo {seen['n']}"})}
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{seen['n']}", "type": "function", "function": call}]}
            out = {"choices": [{"message": msg, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
            data = json.dumps(out).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", seen


class T(unittest.TestCase):
    def run_it(self, warn):
        srv, url, seen = wanderer()
        ws = Path(tempfile.mkdtemp())
        r = run_agent("do something vague", LLM(url, "m", "", 0.0, 100), ToolRunner(ws, runner="plain"), Policy(str(ws)), max_steps=8, approvals="allow", budget_warn=warn)
        srv.shutdown()
        return r, seen

    def test_without_budget_wandering_gives_nothing(self):
        r, _ = self.run_it(False)
        self.assertEqual(r.status, "max_steps"); self.assertEqual(r.final_message, "")

    def test_with_budget_last_step_forces_honest_finish(self):
        r, seen = self.run_it(True)
        self.assertEqual(r.status, "finished"); self.assertIn("Not done", r.final_message)
        self.assertEqual(seen["tools"][-1], ["finish"]); self.assertEqual(r.metrics["budget_forced"], 1)
        self.assertTrue(any("STEP BUDGET" in (m.get("content") or "") for m in r.messages))

    def test_prompts_exist(self):
        self.assertIn("UNCLEAR", PROMPTS["v2"]); self.assertNotIn("UNCLEAR", PROMPTS["v1"])


if __name__ == "__main__":
    unittest.main()


def test_tool_oserror_is_returned_not_raised(tmp_path):
    from smallagent.tools import ToolRunner
    (tmp_path / "math_util").write_text("x")           # a FILE where the model expects a directory
    out = ToolRunner(tmp_path, runner="plain").execute("write_file", {"path": "math_util/a.py", "content": "x"})
    assert out.startswith("ERROR")
