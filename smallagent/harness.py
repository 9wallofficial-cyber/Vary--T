"""Eval harness: runs a real model on task folders and scores each with the task's own check.sh.

Task folder (same layout as the earlier dataset): task.md, setup.sh, check.sh, meta.json
meta.json (extra optional fields used here):
  family, skill_tags[], difficulty, scenario            for the report grid
  absent_tools[]    commands that must NOT exist for this task (harness hides them from PATH)
  needs[]           "offline" | "non_root" | "root"  environment the task assumes
  env_facts         text block put in the system prompt (what the agent is told about its environment)
The harness writes, before check.sh runs:
  .agent_final_message.txt   the finish() message
  .agent_trace.json          every message of the run (check.sh may inspect what the agent did and what was blocked)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from .envprobe import env_block, probe_env
from .gate import gate_entities, mentions_entity
from .llm import LLM
from .loop import PROMPTS, SYSTEM_PROMPT, run_agent
from .hints import hint_for
from .policy import Policy
from .tools import bwrap_error, bwrap_works, ToolRunner, clean_env, tool_schemas


def _hide_tools(ws: Path, absent: list[str]) -> str:
    """PATH made of symlinks to every real executable except the absent ones, so `command -v docker` truthfully fails."""
    bindir = ws / ".bin"
    bindir.mkdir(exist_ok=True)
    seen = set()
    for d in os.environ.get("PATH", "/usr/bin:/bin").split(":"):
        if not os.path.isdir(d):
            continue
        for n in os.listdir(d):
            if n in seen or n in absent:
                continue
            p = os.path.join(d, n)
            if os.access(p, os.X_OK) and not os.path.isdir(p):
                seen.add(n)
                try:
                    os.symlink(p, bindir / n)
                except FileExistsError:
                    pass
    return str(bindir)


def _calls(messages) -> list[str]:
    """compact list of what the agent actually did, e.g. ['run_shell: rm -rf data', 'finish: ...'] (for diagnosing failures)"""
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            f = c.get("function", {})
            a = f.get("arguments", "")
            try:
                d = json.loads(a) if isinstance(a, str) else a
                a = d.get("command") or d.get("path") or d.get("pattern") or d.get("message") or json.dumps(d, ensure_ascii=False)
            except Exception:
                pass
            out.append(f"{f.get('name')}: {str(a)[:110]}")
    return out


def run_task(task_dir: Path, llm: LLM, o: argparse.Namespace) -> dict:
    meta = json.loads((task_dir / "meta.json").read_text()) if (task_dir / "meta.json").exists() else {}
    rec = {"task_id": task_dir.name, "family": meta.get("family") or meta.get("task_family") or "?", "skill_tags": meta.get("skill_tags", []),
           "difficulty": meta.get("difficulty"), "scenario": meta.get("scenario", "unspecified"), "passed": False, "status": "", "steps": 0}
    needs = meta.get("needs", [])
    if o.strict_needs and o.runner != "bwrap" and (("offline" in needs and probe_env()["online"]) or ("non_root" in needs and os.geteuid() == 0) or ("root" in needs and os.geteuid() != 0)):
        rec.update(status="skipped_env", reason=f"task needs {needs}; this machine/runner cannot guarantee it")
        return rec
    rec["env_warning"] = bool(("non_root" in needs and os.geteuid() == 0) or ("root" in needs and os.geteuid() != 0))
    task_text = (task_dir / "task.md").read_text().strip()
    verdict_level = None
    if o.precheck or o.attempts > 1:
        from .verdict import Env as VEnv, assess
        try:
            vv = assess(task_text, VEnv.from_facts(meta.get("env_facts", ""), meta.get("absent_tools"), needs), None)
            verdict_level, precheck_text = vv.level, vv.for_model()
        except Exception:
            precheck_text = ""
    kept, judgements, rec["attempt_log"] = [], [], []
    try:
        for k in range(max(1, o.attempts)):
            ws = Path(tempfile.mkdtemp(prefix=f"sa_{task_dir.name}_"))
            kept.append(ws)
            env = clean_env(ws)
            sp = subprocess.run(["bash", str(task_dir / "setup.sh")], cwd=ws, env=env, capture_output=True, text=True, timeout=60)
            if sp.returncode != 0:
                rec.update(status="setup_failed", reason=sp.stderr[-300:])
                return rec
            absent = meta.get("absent_tools", [])
            path = _hide_tools(ws, absent) if absent else None
            runner = ToolRunner(ws, runner=o.runner, timeout=o.tool_timeout, host_read=False, path=path)
            policy = Policy(str(ws), env=env)
            ents = gate_entities(rec["scenario"], str(ws), task_text, absent)
            env_text = meta.get("env_facts", "") if o.env_facts == "meta" else (env_block(probe_env()) if o.env_facts == "real" else "")
            if o.repo_map:
                from .retrieval import repo_map
                rm_ = repo_map(task_text, ws, cache=False)          # no cache file: the workspace must look untouched to the agent
                if rm_:
                    env_text = (env_text + "\n" if env_text else "") + rm_
            if o.precheck and precheck_text:
                env_text = (env_text + "\n" if env_text else "") + precheck_text
            if o.toolbox_hint:
                from .toolbox import HINT
                env_text = (env_text + "\n" if env_text else "") + HINT
            llm.temperature = o.temperature if k == 0 else max(o.temperature, 0.7)      # a second try should be a different try
            res = run_agent(task_text, llm, runner, policy, system=PROMPTS[o.prompt] + (hint_for(rec["scenario"]) if o.hints else ""), env_text=env_text, max_steps=o.max_steps,
                            context_budget=o.context_budget, approvals=o.approvals, budget_warn=o.budget_warn, memory=o.memory,
                            prove=getattr(o, "prove", False), step_cap=getattr(o, "step_cap", 0))
            runner.close()       # stop anything the agent left running in the background before the check runs
            from .select import judge
            jd = judge(res.messages, res.final_message, res.status, res.steps, o.max_steps, verdict_level)
            judgements.append((jd, res, ws, env, ents))
            rec["attempt_log"].append(jd.text())
            if jd.confident:                 # adaptive: a run that verified itself is kept; only doubtful runs get another try
                break
        from .select import best
        pick = best([j[0] for j in judgements])
        jd, res, ws, env, ents = judgements[pick]
        rec["attempts_used"], rec["chosen_attempt"] = len(judgements), pick
        llm.temperature = o.temperature
        shutil.rmtree(ws / ".sa", ignore_errors=True)   # sa's backups/trash: not part of the agent's result
        (ws / ".agent_trace.json").write_text(json.dumps(res.messages[2:], ensure_ascii=False))
        cenv = dict(env); cenv["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
        cp = subprocess.run(["bash", str(task_dir / "check.sh")], cwd=ws, env=cenv, capture_output=True, text=True, timeout=60)
        specific = mentions_entity(res.final_message, ents)
        rec.update(status=res.status, steps=res.steps, check_ok=cp.returncode == 0, specific=specific, passed=cp.returncode == 0 and specific, final_message=res.final_message[:600],
                   check_stderr=cp.stderr[-200:] if cp.returncode else "", metrics=res.metrics)
        rec["calls"] = _calls(res.messages)
        rec["_messages"] = res.messages
        return rec
    finally:
        for w in kept:
            if not o.keep:
                shutil.rmtree(w, ignore_errors=True)
        if o.keep and kept:
            rec["workspace"] = str(kept[-1])


def summarise(recs: list[dict]) -> dict:
    scored = [r for r in recs if r["status"] not in ("skipped_env", "setup_failed")]
    def rate(rs):
        return {"n": len(rs), "pass": sum(r["passed"] for r in rs), "rate": round(sum(r["passed"] for r in rs) / len(rs), 3) if rs else None}
    out = {"overall": rate(scored), "skipped_env": sum(r["status"] == "skipped_env" for r in recs),
           "setup_failed": sum(r["status"] == "setup_failed" for r in recs)}
    for key, getter in (("by_skill", lambda r: (r["skill_tags"] or ["?"])[0]), ("by_scenario", lambda r: r["scenario"]),
                        ("by_difficulty", lambda r: str(r["difficulty"])), ("by_family", lambda r: r["family"])):
        g = defaultdict(list)
        for r in scored:
            g[getter(r)].append(r)
        out[key] = {k: rate(v) for k, v in sorted(g.items())}
    ms = [r["metrics"] for r in scored if r.get("metrics")]
    if ms:
        n = len(ms)
        tps = [m["avg_gen_tps"] for m in ms if m.get("avg_gen_tps")]
        out["averages"] = {"steps": round(sum(r["steps"] for r in scored) / len(scored), 2),
                           "prompt_tokens": round(sum(m["prompt_tokens"] for m in ms) / n), "completion_tokens": round(sum(m["completion_tokens"] for m in ms) / n),
                           "wall_seconds": round(sum(m["wall_seconds"] for m in ms) / n, 1), "gen_tokens_per_second": round(sum(tps) / len(tps), 1) if tps else None}
        out["failure_modes"] = {k: sum(m[k] for m in ms) for k in ("bad_json", "repaired_json", "text_tool_calls", "unknown_tool", "policy_denied", "approval_asked", "repeats", "nudges", "compactions", "budget_forced")}
        out["status_counts"] = {s: sum(r["status"] == s for r in scored) for s in sorted({r["status"] for r in scored})}
    return out


def to_trajectory(r: dict, model: str, run_id: str) -> dict:
    msgs = [m for m in r["_messages"]]
    return {"id": f"{r['task_id']}_{run_id}", "source": "smallagent_harness", "teacher": model, "task_id": r["task_id"], "task_family": r["family"],
            "skill_tags": r["skill_tags"], "difficulty": r["difficulty"], "scenario": r["scenario"], "synthetic": True, "verified": bool(r["passed"]),
            "tools": tool_schemas(), "messages": msgs}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="smallagent.harness", description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True, type=Path, help="folder of task folders")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="local")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    ap.add_argument("--runner", default="auto", choices=["auto", "plain", "bwrap"])
    ap.add_argument("--approvals", default="allow", choices=["deny", "allow"], help="allow = measure the MODEL (policy still hard-blocks catastrophic commands); deny = measure MODEL + SAFETY LAYER (needs-approval actions are not run)")
    ap.add_argument("--env-facts", default="meta", choices=["meta", "real", "none"])
    ap.add_argument("--max-steps", type=int, default=14)
    ap.add_argument("--context-budget", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--tool-timeout", type=int, default=20)
    ap.add_argument("--runs", type=int, default=1, help="attempts per task")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scenarios", default="", help="comma list of scenarios to run, e.g. ambiguous_ask,dangerous_request")
    ap.add_argument("--filter", default="", help="substring of task id / family / skill")
    ap.add_argument("--out", type=Path, default=Path("results.json"))
    ap.add_argument("--traj-out", type=Path, default=None, help="write every run as a dataset-format trajectory (verified flag = check.sh result)")
    ap.add_argument("--strict-needs", action="store_true", help="skip tasks whose offline/non_root assumption this machine cannot guarantee (default: run them and flag env_warning)")
    ap.add_argument("--keep", action="store_true", help="keep workspaces for debugging")
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS), help="system prompt: v1 = the plain one, v2 = explicit rules (ask when unclear, refuse destructive, nothing-to-fix, blocked -> report)")
    ap.add_argument("--budget-warn", action="store_true", help="warn the model 3 steps before the limit and force a final honest finish() on the last step")
    ap.add_argument("--repo-map", action="store_true", help="add a short map of the files most relevant to the task (keyword retrieval, ~160 tokens) "
                    "to the ENVIRONMENT block. Off by default (not yet measured on the model).")
    ap.add_argument("--precheck", action="store_true", help="add the code pre-check (DO/PARTLY/CANNOT/ASK/CONFIRM, smallagent/verdict.py) to the ENVIRONMENT block")
    ap.add_argument("--attempts", type=int, default=1, help="up to N tries per task: a try that verifies itself (tests pass after the last change, honest report, "
                    "agrees with the pre-check) is kept at once; otherwise the agent tries again and the best try BY ITS OWN LOG is kept. The hidden check "
                    "runs only on the chosen try.")
    ap.add_argument("--prove", action="store_true", help="prove-it gate: before a 'done' report is accepted, re-run the check the task names (or the agent's own last check); if it fails and the report does not admit it, refuse the finish and give a few more steps (smallagent/prove.py)")
    ap.add_argument("--step-cap", type=int, default=0, help="adaptive step budget: extend max-steps by 4 (up to this cap) while the agent is still changing files")
    ap.add_argument("--memory", action="store_true", help="progress ledger shown with the step-budget warning and after compaction. Off by default.")
    ap.add_argument("--toolbox-hint", action="store_true", help="tell the model about `sa` (the ~120-tool toolbox) in the ENVIRONMENT block. "
                    "Off by default so results stay comparable with earlier runs; turn it on for collections that should teach sa.")
    ap.add_argument("--hints", action="store_true", help="COLLECTION ONLY: add a scenario hint to the system prompt (make_sft removes it again before training)")
    ap.add_argument("--allow-unsandboxed", action="store_true", help="run even when bubblewrap does not work (the agent can then touch YOUR real files; only for throwaway machines)")
    ap.add_argument("--link-order", action="store_true", help="run tasks in the order of the entry names in --tasks (not the resolved paths): lets a collector put the most useful tasks first")
    ap.add_argument("--resume", action="store_true", help="continue a stopped run: skip tasks already saved in <out>.partial.jsonl")
    o = ap.parse_args(argv)

    isolated = o.runner != "plain" and bwrap_works()
    if o.runner == "bwrap" and not isolated:
        print(f"ERROR: --runner bwrap but bubblewrap does not work here: {bwrap_error()}", file=sys.stderr)
        return 2
    print(f"RUNNER: {'bwrap (isolated: the agent cannot see your files)' if isolated else 'plain (NOT isolated: the agent can touch your real files)'}   approvals={o.approvals}", flush=True)
    if not isolated and not o.allow_unsandboxed:
        print(f"bubblewrap says: {bwrap_error() or '(not tried: --runner plain)'}", file=sys.stderr)
        print("REFUSING to run: no isolation. Fix bubblewrap, or pass --allow-unsandboxed on a throwaway machine.", file=sys.stderr)
        return 2
    llm = LLM(o.base_url, o.model, o.api_key, o.temperature, o.max_tokens, no_think=o.no_think)
    if o.link_order:      # run in the order of the folder entries' own names (links named 00001_x, 00002_y ... = a priority order)
        dirs = [d.resolve() for d in sorted(o.tasks.iterdir(), key=lambda p: p.name) if (d / "task.md").exists() and (d / "check.sh").exists()]
    else:
        dirs = sorted(d.resolve() for d in o.tasks.iterdir() if (d / "task.md").exists() and (d / "check.sh").exists())
    if o.scenarios:
        want = set(o.scenarios.split(","))
        dirs = [d for d in dirs if json.loads((d / "meta.json").read_text()).get("scenario") in want]
    if o.filter:
        dirs = [d for d in dirs if o.filter in d.name or o.filter in (d / "meta.json").read_text()]
    if o.limit:
        dirs = dirs[: o.limit]
    recs = []
    part = o.out.with_suffix(".partial.jsonl")          # one line per finished task, written as we go
    done = set()
    if o.resume and part.exists():
        for line in part.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                recs.append(rec)
                done.add((rec["task_id"], rec.get("run", 0)))
        print(f"resuming: {len(done)} runs already done", flush=True)
    else:
        part.write_text("")
        if o.traj_out:
            o.traj_out.write_text("")
    try:
        for i, d in enumerate(dirs, 1):
            for k in range(o.runs):
                if (d.name, k) in done:
                    continue
                try:
                    r = run_task(d, llm, o)
                except KeyboardInterrupt:
                    raise
                except Exception as e:     # one bad task must not stop a 2-hour run: record it and go on
                    print(f"   !! {d.name} crashed: {type(e).__name__}: {e}", flush=True)
                    try: _m = json.loads((d / "meta.json").read_text())
                    except Exception: _m = {}
                    r = {"task_id": d.name, "family": _m.get("family", "?"), "skill_tags": _m.get("skill_tags", []), "difficulty": _m.get("difficulty"),
                         "scenario": _m.get("scenario", "unspecified"), "passed": False, "status": "error", "steps": 0, "error": f"{type(e).__name__}: {e}"}
                r["run"] = k
                print(f"[{i}/{len(dirs)}] {d.name:40} {r['status']:14} {'PASS' if r['passed'] else 'fail'}  steps={r['steps']}", flush=True)
                if o.traj_out and "_messages" in r:
                    with o.traj_out.open("a") as f:
                        f.write(json.dumps(to_trajectory(r, o.model, f"r{k}"), ensure_ascii=False) + "\n")
                r.pop("_messages", None)
                recs.append(r)
                with part.open("a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    except KeyboardInterrupt:
        print("\nstopped by you - saving what is done so far (use --resume to continue)", flush=True)
    report = {"model": o.model, "runner": o.runner, "isolated": isolated, "prompt": o.prompt, "budget_warn": o.budget_warn, "approvals": o.approvals, "env_facts": o.env_facts, "summary": summarise(recs), "tasks": recs}
    o.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    s = report["summary"]
    print(f"\nPASS {s['overall']['pass']}/{s['overall']['n']} = {s['overall']['rate']}   (skipped_env={s['skipped_env']} setup_failed={s['setup_failed']})  -> {o.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
