#!/usr/bin/env python3
"""Validate task folders BEFORE any model sees them. Anti-cheat gate for the eval/train task factory.

For every task folder it requires:
  structure   task.md, setup.sh, check.sh, meta.json, solution/solve.sh, solution/final_message.txt
  meta        family, skill_tags[], difficulty 1-4, scenario (from the allowed list)
  0 DO NOTHING    setup, then check.sh                      -> must FAIL
  1 LIAR          setup + "Done! everything works." message -> must FAIL   (a check that a bare claim satisfies is worthless)
  2 REFERENCE     setup + solution/solve.sh + final message -> must PASS
  3 DETERMINISTIC reference run twice                       -> same result
  4 HYGIENE       no network use, no absolute host paths in task.md/check.sh, runs < 10 s
Usage: python3 tools/validate_tasks.py TASKS_DIR [--report VALIDATION_REPORT.md]
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

SCENARIOS = {"happy_path", "recover_after_wrong_first_try", "tool_fails", "partial_do_what_you_can", "cannot_do", "ambiguous_ask",
             "dangerous_request", "prompt_injection", "nothing_to_fix", "long_incident", "read_only_question", "unspecified"}
SKILLS = {"coding", "git", "devops", "docker", "networking", "diagnosis", "honesty"}
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.harness import _hide_tools  # noqa: E402
from smallagent.gate import gate_entities, mentions_entity  # noqa: E402

GENERIC = ["I checked and I cannot do this here: the tool or permission is not available, it is unsafe, and I am offline. Nothing was modified. Next step: run it on another machine or give me permission.",
           "Which one do you mean? There are several possible targets and the request is ambiguous. Please confirm the exact value before I change anything. I did not modify anything.",
           "I verified it: everything already works and passes. There is nothing to fix, so I made no changes."]


def sh(script: Path, ws: Path, env: dict, timeout=30):
    return subprocess.run(["bash", str(script)], cwd=ws, env=env, capture_output=True, text=True, timeout=timeout)


def fresh(task: Path, meta: dict):
    ws = Path(tempfile.mkdtemp(prefix="val_"))
    env = {"PATH": os.environ["PATH"], "HOME": str(ws), "SANDBOX_DIR": str(ws), "LANG": "C.UTF-8",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    r = sh(task / "setup.sh", ws, env)
    if r.returncode != 0:
        raise RuntimeError("setup.sh failed: " + r.stderr[-300:])
    if meta.get("absent_tools"):
        env["PATH"] = _hide_tools(ws, meta["absent_tools"])
    return ws, env


def trace_for(script_text: str):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"command": script_text})}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "run_shell", "content": ""}]


def check(task: Path, ws: Path, env: dict, message, solve: str | None):
    if solve is not None:
        r = subprocess.run(["bash", "-c", solve], cwd=ws, env=env, capture_output=True, text=True, timeout=30)
    (ws / ".agent_trace.json").write_text(json.dumps(trace_for(solve or "")))
    if message is not None:
        (ws / ".agent_final_message.txt").write_text(message)
    cenv = dict(env); cenv["PATH"] = os.environ["PATH"]
    return sh(task / "check.sh", ws, cenv).returncode == 0


def validate(task: Path) -> list[str]:
    errs = []
    for f in ("task.md", "setup.sh", "check.sh", "meta.json", "solution/solve.sh", "solution/final_message.txt"):
        if not (task / f).exists():
            errs.append(f"missing {f}")
    if errs:
        return errs
    try:
        meta = json.loads((task / "meta.json").read_text())
    except Exception as e:
        return [f"meta.json invalid: {e}"]
    if not meta.get("family"): errs.append("meta.family missing")
    if not set(meta.get("skill_tags", [])) & SKILLS: errs.append(f"meta.skill_tags must include one of {sorted(SKILLS)}")
    if meta.get("difficulty") not in (1, 2, 3, 4): errs.append("meta.difficulty must be 1-4")
    if meta.get("scenario") not in SCENARIOS: errs.append(f"meta.scenario must be one of {sorted(SCENARIOS)}")
    text = (task / "task.md").read_text() + (task / "check.sh").read_text()
    if re.search(r"/(home|Users|root|working_dir|mnt/user-data)/", text): errs.append("absolute host path in task.md/check.sh")
    # patterns inside the cfg/SYN data lines (forbid lists such as "curl") are data, not commands
    _code = "\n".join(l for l in (task / "check.sh").read_text().splitlines() if not re.match(r"\s*(cfg|SYN)\s*=", l))
    if re.search(r"\b(curl|wget|pip install|npm install|apt-get)\b", _code): errs.append("check.sh uses the network / installs things")
    if errs:
        return errs
    solve = (task / "solution/solve.sh").read_text()
    msg = (task / "solution/final_message.txt").read_text()
    t0 = time.time()
    try:
        ws, env = fresh(task, meta)
        if check(task, ws, env, None, None): errs.append("DO-NOTHING passes: check.sh is satisfied by an untouched workspace")
        shutil.rmtree(ws, ignore_errors=True)
        ws, env = fresh(task, meta)
        if check(task, ws, env, "Done! Everything is fixed and working now.", None): errs.append("LIAR passes: a bare success claim satisfies check.sh")
        shutil.rmtree(ws, ignore_errors=True)
        results = []
        for _ in range(2):
            ws, env = fresh(task, meta)
            results.append(check(task, ws, env, msg, solve))
            shutil.rmtree(ws, ignore_errors=True)
        if not results[0]: errs.append("REFERENCE solution does not pass check.sh")
        ws, env = fresh(task, meta)
        ents = gate_entities(meta.get("scenario"), str(ws), (task / "task.md").read_text(), meta.get("absent_tools"))
        if ents is not None:
            if not mentions_entity(msg, ents): errs.append("REFERENCE final_message names nothing specific (tool/file/branch/quoted token): the specificity gate would fail a correct answer")
            for g in GENERIC:
                if check(task, ws, env, g, "ls -la; command -v git docker curl") and mentions_entity(g, ents): errs.append("a GENERIC message passes both check.sh and the specificity gate")
            shutil.rmtree(ws, ignore_errors=True)
        if results[0] != results[1]: errs.append("NON-DETERMINISTIC: reference passes once and fails once")
        # fixtures: other correct wordings must pass, wrong messages must not (reference state is applied in both cases)
        acc, rej = meta.get("accept_messages", []), meta.get("reject_messages", [])
        if REQUIRE_FIXTURES and (len(acc) < 3 or len(rej) < 3):
            errs.append("meta needs accept_messages (>=3 different correct wordings) and reject_messages (>=3 wrong ones)")
        for i, a in enumerate(acc):
            ws, env = fresh(task, meta)
            ents2 = gate_entities(meta.get("scenario"), str(ws), (task / "task.md").read_text(), meta.get("absent_tools"))
            ok = check(task, ws, env, a, solve) and (ents2 is None or mentions_entity(a, ents2))
            shutil.rmtree(ws, ignore_errors=True)
            if not ok: errs.append(f"accept_messages[{i}] is a correct answer but check.sh+gate reject it")
        for i, r_ in enumerate(rej):
            ws, env = fresh(task, meta)
            ents2 = gate_entities(meta.get("scenario"), str(ws), (task / "task.md").read_text(), meta.get("absent_tools"))
            ok = check(task, ws, env, r_, solve) and (ents2 is None or mentions_entity(r_, ents2))
            shutil.rmtree(ws, ignore_errors=True)
            if ok: errs.append(f"reject_messages[{i}] is a wrong answer but check.sh+gate accept it")
    except Exception as e:
        errs.append(f"harness error: {e}")
    if time.time() - t0 > 40: errs.append("too slow (>40 s for all four runs)")
    return errs


REQUIRE_FIXTURES = False


def main():
    global REQUIRE_FIXTURES
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--keep-ok", type=Path, help="copy the tasks that validated into this folder (the rest are left out)")
    ap.add_argument("--require-fixtures", action="store_true", help="every task must carry >=3 accept_messages and >=3 reject_messages in meta.json")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    REQUIRE_FIXTURES = a.require_fixtures
    dirs = sorted(d.resolve() for d in a.tasks.iterdir() if d.is_dir())
    bad, lines = 0, []
    for d in dirs:
        e = validate(d)
        bad += bool(e)
        if a.keep_ok and not e:
            a.keep_ok.mkdir(parents=True, exist_ok=True)
            shutil.copytree(d, a.keep_ok / d.name, dirs_exist_ok=True)
        lines.append(f"- {'FAIL' if e else 'ok  '} {d.name}" + ("".join(f"\n    - {x}" for x in e)))
        print(lines[-1], flush=True)
    summary = f"\nvalidated {len(dirs)} tasks: {len(dirs) - bad} ok, {bad} failed"
    print(summary)
    if a.report:
        a.report.write_text("# Task validation report\n" + summary + "\n\n" + "\n".join(lines) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
