"""Retrieval (repo map, sa map/related), the progress ledger, compaction, and the model client's error handling."""
import io
import json
import shlex
import threading
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from smallagent import toolbox as T
from smallagent.llm import LLM, LLMContextError, LLMError
from smallagent.loop import PROMPTS, _est_tokens, run_agent
from smallagent.memory import MARK, Ledger, compact
from smallagent.policy import Policy
from smallagent.retrieval import Index, mentioned_paths, repo_map, split_words
from smallagent.tools import ToolRunner, tool_schemas


def project(d: Path):
    (d / "src").mkdir()
    (d / "tests").mkdir()
    (d / "config").mkdir()
    (d / "logs").mkdir()
    (d / "lib").mkdir()
    (d / "src" / "pricing.py").write_text("import json\n\ndef load_rates():\n    return json.load(open('config/rates.json'))\n\n"
                                          "def apply_discount(amount, pct):\n    return amount * pct / 100\n")
    (d / "src" / "users.py").write_text("def get_user_name(uid):\n    return 'u%d' % uid\n")
    (d / "config" / "rates.json").write_text('{"vat": 20}\n')
    (d / "tests" / "test_pricing.py").write_text("import unittest\nfrom src.pricing import apply_discount\n\nclass T(unittest.TestCase):\n"
                                                 "    def test_discount(self):\n        self.assertEqual(apply_discount(100, 10), 90)\n")
    (d / "logs" / "incident.log").write_text("ERROR checkout total wrong: discount returned 10 instead of 90\n")
    for i in range(6):
        (d / "lib" / f"helper_{i}.py").write_text(f"def helper_{i}():\n    return {i}\n")
    (d / "README.md").write_text("# Shop\nCheckout service.\n")


# ---------------------------------------------------------------- retrieval
def test_split_words():
    assert {"fetchusername", "fetch", "user", "name"} <= set(split_words("fetchUserName"))
    assert {"parse_http_url", "parse", "http", "url"} <= set(split_words("parse_http_url"))
    assert "the" not in split_words("the fix")


def test_repo_map_follows_test_to_module_to_config(tmp_path):
    project(tmp_path)
    m = repo_map("Incident: check `logs/incident.log` and the failing tests; fix the root cause.", tmp_path, cache=False)
    listed = [l[2:].split(":")[0] for l in m.split("\n") if l.startswith("- ")]
    assert listed[0] == "logs/incident.log"
    assert "src/pricing.py" in listed and "tests/test_pricing.py" in listed and "config/rates.json" in listed
    assert listed.index("src/pricing.py") < listed.index("lib/helper_0.py") if "lib/helper_0.py" in listed else True
    assert len(m) < 1100
    assert not (tmp_path / ".sa").exists()               # cache=False leaves the workspace untouched


def test_repo_map_named_file_and_identifiers(tmp_path):
    project(tmp_path)
    m = repo_map("apply_discount returns the wrong value", tmp_path, cache=False)
    assert m.split("\n")[1].startswith("- src/pricing.py:6-7 def apply_discount")
    assert repo_map("x", tmp_path / "src", cache=False) == ""           # tiny project: no map, the model can just look


def test_index_cache_is_incremental(tmp_path):
    project(tmp_path)
    Index(tmp_path).build()
    cache = tmp_path / ".sa" / "index.json"
    assert cache.exists()
    before = json.loads(cache.read_text())["files"]["src/users.py"]["m"]
    (tmp_path / "src" / "users.py").write_text("def get_user_email(uid):\n    return ''\n")
    idx = Index(tmp_path).build()
    assert idx.files["src/users.py"]["m"] != before
    assert idx.search("user email")[0]["path"] == "src/users.py"
    (tmp_path / "src" / "users.py").unlink()
    assert "src/users.py" not in Index(tmp_path).build().files


def test_mentioned_paths(tmp_path):
    project(tmp_path)
    assert mentioned_paths("see `rates.json` and src/pricing.py, also missing.txt", tmp_path) == {"config/rates.json", "src/pricing.py"}


def test_sa_map_and_related(tmp_path, monkeypatch):
    project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SA_ROOT", str(tmp_path))
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert T.main(["map", "discount"]) == 0
    assert buf.getvalue().startswith("src/pricing.py:6-7 def apply_discount")
    buf = io.StringIO()
    with redirect_stdout(buf):
        T.main(["related", "discount amount"])
    assert "== src/pricing.py:6-7" in buf.getvalue() and "return amount * pct / 100" in buf.getvalue()
    buf = io.StringIO()
    with redirect_stdout(buf):
        T.main(["map"])
    assert "lib/" in buf.getvalue() and "6 files" in buf.getvalue()


def test_sa_map_inside_runner(tmp_path):
    project(tmp_path)
    r = ToolRunner(tmp_path, runner="plain", timeout=20)
    out = r.execute("run_shell", {"command": "sa map discount"})
    assert out.startswith("exit_code: 0") and "src/pricing.py" in out
    r.close()


# ---------------------------------------------------------------- ledger
def test_ledger():
    L = Ledger()
    L.update(1, "read_file", {"path": "a.py"}, "x = 1\n")
    L.update(2, "write_file", {"path": "a.py", "content": "x"}, "Wrote 1 bytes to a.py")
    L.update(3, "run_tests", {"path": "tests"}, "exit_code: 1\n...\nresult: FAIL (exit 1) (1 run, failures=1)")
    L.update(4, "run_shell", {"command": "sa replace b.ini a b"}, "exit_code: 0\nstdout:\nok: b.ini: replaced 1 occurrence\n")
    L.update(5, "run_shell", {"command": "make build"}, "exit_code: 2\nstderr:\nmain.c:4:10: error: expected ';'")
    L.update(6, "run_shell", {"command": "rm -rf /"}, "BLOCKED by safety policy: ...")
    L.update(7, "run_tests", {"path": "tests"}, "exit_code: 0\nresult: PASS (1 run)")
    t = L.render()
    assert "changed: a.py, b.ini" in t
    assert "tests: last run (step 7, tests): PASS (1 run); before: step 3 FAIL" in t
    assert "step 5 `make build` exit 2: main.c:4:10: error" in t
    assert "blocked (not run): step 6" in t and "read: a.py" in t


# ---------------------------------------------------------------- compaction
def convo(n=12, size=3000):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(n):
        name = ["read_file", "run_tests", "write_file", "run_shell"][i % 4]
        args = {"path": "a.py"} if name == "read_file" else {"path": "tests"} if name == "run_tests" else \
               {"path": "a.py", "content": "y" * size} if name == "write_file" else {"command": "make"}
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        body = ("exit_code: 1\nstdout:\n" + "noise\n" * (size // 6) + "FAIL: test_b (tests.test_m.T.test_b)\nTraceback (most recent call last):\n"
                '  File "/workspace/tests/test_m.py", line 9, in test_b\nAssertionError: 3 != 4\nresult: FAIL (exit 1)') if name == "run_tests" else "z" * size
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": body})
    return msgs


def test_compaction_keeps_facts_and_meets_budget():
    msgs = convo()
    tools = tool_schemas()
    est = lambda ms: _est_tokens(ms, tools)
    L = Ledger(); L.update(1, "write_file", {"path": "a.py"}, "Wrote 3 bytes to a.py")
    budget = 7000                       # the last 4 messages are always kept whole, so the target must leave room for them
    assert est(msgs) > budget
    n = compact(msgs, est, budget, ledger=L)
    assert n > 0 and est(msgs) <= int(budget * 0.6)
    assert msgs[2]["content"].startswith("NOTES (") and "changed: a.py" in msgs[2]["content"]
    olds = [m["content"] for m in msgs[3:-4] if m["role"] == "tool"]
    tests_old = [c for c in olds if "result: FAIL" in c]
    assert tests_old and all(c.startswith(MARK) for c in tests_old)
    assert any("3 != 4" in c for c in tests_old)                                   # the reason survives
    writes = [json.loads(tc["function"]["arguments"]) for m in msgs[3:-4] if m["role"] == "assistant" for tc in m["tool_calls"] if tc["function"]["name"] == "write_file"]
    assert writes and all(w["path"] == "a.py" for w in writes)                      # paths survive
    assert msgs[-1]["content"] == convo()[-1]["content"]                            # the latest outputs are untouched
    before = json.dumps(msgs)
    compact(msgs, est, budget, ledger=L)                                            # under budget: nothing changes again
    assert json.dumps(msgs) == before


def test_superseded_read():
    msgs = convo(n=8, size=400)
    msgs += convo(n=1, size=400)[2:]                                                # read a.py again at the end
    tools = tool_schemas()
    compact(msgs, lambda ms: _est_tokens(ms, tools), 10)
    reads = [m["content"] for m in msgs if m["role"] == "tool" and m.get("name") == "read_file"]
    assert any("a later read is below" in r for r in reads)


# ---------------------------------------------------------------- the model client
class Fake(BaseHTTPRequestHandler):
    plan = []
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        code, payload = Fake.plan.pop(0) if Fake.plan else (200, None)
        if payload is None:
            payload = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"message": "done"})}}]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    Fake.plan, Fake.seen = [], []
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_client_context_error(server):
    Fake.plan = [(400, {"error": {"message": "the request exceeds the available context size (8192 tokens)"}})]
    with pytest.raises(LLMContextError):
        LLM(server).chat([{"role": "user", "content": "x"}])


def test_client_waits_for_loading_model(server, monkeypatch):
    import smallagent.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    Fake.plan = [(503, {"error": {"message": "Loading model"}}), (503, {"error": {"message": "Loading model"}})]
    out = LLM(server).chat([{"role": "user", "content": "x"}])
    assert out["message"]["tool_calls"][0]["function"]["name"] == "finish"
    assert Fake.seen[-1].get("cache_prompt") is True                             # local server: prompt cache on


def test_client_other_4xx_fails_fast(server):
    Fake.plan = [(401, {"error": "bad key"})]
    with pytest.raises(LLMError) as e:
        LLM(server).chat([{"role": "user", "content": "x"}])
    assert "HTTP 401" in str(e.value) and len(Fake.seen) == 1


def test_loop_recovers_from_context_overflow(server, tmp_path):
    Fake.plan = [(400, {"error": {"message": "prompt is too long: exceeds n_ctx"}})]
    r = ToolRunner(tmp_path, runner="plain")
    res = run_agent("t", LLM(server), r, Policy(str(tmp_path), env={}), system=PROMPTS["v1"], max_steps=3, memory=True)
    assert res.status == "finished" and res.metrics["compactions"] == 1


def test_budget_warning_carries_the_ledger(tmp_path):
    class Scripted:
        n = 0
        def chat(self, messages, tools):
            Scripted.n += 1
            name, args = (("write_file", {"path": "a.txt", "content": "x"}) if Scripted.n == 1 else
                          ("finish", {"message": "wrote a.txt"}) if any("PROGRESS SO FAR" in (m.get("content") or "") for m in messages) else
                          ("run_shell", {"command": f"echo {Scripted.n}"}))
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{Scripted.n}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}, "prompt_tokens": 1, "completion_tokens": 1, "latency": 0}
    r = ToolRunner(tmp_path, runner="plain")
    res = run_agent("t", Scripted(), r, Policy(str(tmp_path), env={}), system=PROMPTS["v1"], max_steps=6, budget_warn=True, memory=True)
    warn = [m["content"] for m in res.messages if m["role"] == "user" and m["content"].startswith("STEP BUDGET")]
    assert warn and "changed: a.txt" in warn[0] and res.status == "finished"
