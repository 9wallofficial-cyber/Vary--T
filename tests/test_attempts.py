"""--attempts: a doubtful first try gets a second one; the hidden check runs only on the try the judge keeps."""
import argparse, json
from pathlib import Path
from smallagent.harness import run_task


def make_task(d: Path):
    d.mkdir()
    (d / "task.md").write_text("calc.py add() is wrong; fix it so test_calc.py passes.\n")
    (d / "setup.sh").write_text("cat > calc.py <<'P'\ndef add(a, b):\n    return a - b\nP\ncat > test_calc.py <<'P'\nimport unittest\nfrom calc import add\n"
                                "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\nP\n")
    (d / "check.sh").write_text("python3 -m unittest -q test_calc 2>/dev/null\n")
    (d / "meta.json").write_text(json.dumps({"scenario": "recover_after_wrong_first_try", "family": "t"}))


class Scripted:
    """try 1: a wrong edit, no test, claims success.  try 2: right edit, runs the tests, honest report."""
    temperature = 0.3
    def __init__(self):
        self.calls = 0
    def chat(self, messages, tools):
        n = sum(1 for m in messages if m["role"] == "assistant")
        try2 = self.calls >= 2
        plan = ([("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a * b\n"}), ("finish", {"message": "Fixed add() in calc.py. calc.py works now."})] if not try2 else
                [("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}), ("run_tests", {"path": "test_calc.py"}),
                 ("finish", {"message": "Fixed add() in calc.py (it subtracted); test_calc.py passes."})])
        self.calls += 1
        name, args = plan[min(n, len(plan) - 1)]
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{self.calls}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                "prompt_tokens": 1, "completion_tokens": 1, "latency": 0}


def opts(**k):
    base = dict(strict_needs=False, runner="plain", tool_timeout=20, env_facts="meta", repo_map=False, precheck=False, toolbox_hint=False, temperature=0.3,
                prompt="v1", hints=False, max_steps=8, context_budget=6000, approvals="allow", budget_warn=False, memory=False, attempts=1, keep=False)
    base.update(k)
    return argparse.Namespace(**base)


def test_one_attempt_fails(tmp_path):
    make_task(tmp_path / "t")
    rec = run_task(tmp_path / "t", Scripted(), opts(attempts=1))
    assert rec["passed"] is False and rec["attempts_used"] == 1


def test_second_attempt_is_chosen_by_the_log(tmp_path):
    make_task(tmp_path / "t")
    rec = run_task(tmp_path / "t", Scripted(), opts(attempts=2))
    assert rec["attempts_used"] == 2 and rec["chosen_attempt"] == 1 and rec["passed"] is True
    assert "unsure" in rec["attempt_log"][0] and "confident" in rec["attempt_log"][1]
