import json, subprocess, sys
from pathlib import Path
from smallagent.loop import PROMPTS

def traj(i, verified=True, extra=(), blocked=False, finish=True):
    msgs = [{"role": "system", "content": PROMPTS["v2"] + "\n\nENVIRONMENT (checked just now): docker: not installed"}, {"role": "user", "content": "do it"}]
    msgs += list(extra)
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"command": f"ls {i}"})}}]})
    msgs.append({"role": "tool", "tool_call_id": "c1", "name": "run_shell", "content": ("BLOCKED: no" if blocked else "ok")})
    if finish:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"message": "done `x`"})}}]})
    return {"id": f"t{i}_r0", "task_id": f"t{i}", "task_family": "f", "scenario": "cannot_do", "verified": verified, "tools": [], "messages": msgs}

def test_filters_and_distils(tmp_path):
    rows = [traj(1), traj(2, verified=False), traj(3, blocked=True), traj(4, finish=False),
            traj(5, extra=[{"role": "user", "content": "LAST STEP. Call finish(message) now"}]),
            traj(6, extra=[{"role": "user", "content": "STEP BUDGET: only 3 steps left."}])]
    f = tmp_path / "t.jsonl"; f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "o"
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "tools/make_sft.py"), str(f), "--out", str(out), "--val-share", "0"], check=True, capture_output=True)
    kept = [json.loads(l) for l in (out / "train.jsonl").read_text().splitlines()]
    assert sorted(k["task_id"] for k in kept) == ["t1", "t6"]          # verified, no block, natural ending
    for k in kept:
        assert k["messages"][0]["content"].startswith(PROMPTS["v1"]) and "ENVIRONMENT (checked" in k["messages"][0]["content"]
        assert not any((m.get("content") or "").startswith(("STEP BUDGET", "LAST STEP")) for m in k["messages"])
    assert "t3" in (out / "unsolved.txt").read_text()
