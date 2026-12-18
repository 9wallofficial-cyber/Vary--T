"""smallagent: the one command a person types.

  smallagent verdict "task"            can I do this? (code only, no model, no changes)
  smallagent run "task"                work on a COPY of the folder, show the changes, ask, then apply
  smallagent history | undo            what was applied here, and take it back
  smallagent audit trace.json          check a finished report against its run log

`run` never touches your real files until you say yes. After applying you can run `smallagent undo`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import preview as pv
from .auditor import audit
from .envprobe import env_block, probe_env
from .llm import LLM
from .loop import PROMPTS, run_agent
from .policy import Policy
from .recon import recon
from .tools import ToolRunner, bwrap_works
from .verdict import Env, assess


def _ask_yes(prompt: str, default: bool = False) -> bool:
    try:
        a = input(f"{prompt} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    except EOFError:
        return default
    return default if not a else a[0] == "y"


def cmd_verdict(a) -> int:
    ws = Path(a.workspace).resolve()
    v = assess(a.task, Env.probe(check_network=not a.no_network), ws)
    print(v.text())
    return {"DO": 0, "PARTLY": 0, "CANNOT": 3, "ASK": 4, "CONFIRM": 5}.get(v.level, 0)


def cmd_run(a) -> int:
    real = Path(a.workspace).resolve()
    if not real.is_dir():
        print(f"not a folder: {real}", file=sys.stderr)
        return 2
    info = probe_env(check_network=not a.no_network)
    v = assess(a.task, Env.probe(check_network=not a.no_network), real)
    print(v.text())
    if v.level == "CANNOT" and not a.force:
        print("\nI will not start: the main step cannot be done here. Use --force to let the agent try anyway.")
        return 3
    if v.level == "ASK" and not a.yes:
        print("\nNothing was changed. Answer the question above and run again with the exact file named.")
        return 4
    extra = ""
    if a.recon:
        r = recon(real)
        extra = r.text()
        print("\n" + extra)
        if r.unsaved_work and not a.yes and not _ask_yes("\nThere is unsaved work in this folder. Continue? (the agent only touches a copy)", True):
            return 1
    try:
        p = pv.Preview.create(real)
    except pv.PreviewError as e:
        print(f"cannot make a safe copy: {e}", file=sys.stderr)
        return 2
    runner = ToolRunner(p.work, runner="auto", timeout=a.tool_timeout)
    iso = runner.runner == "bwrap"
    print(f"\nWorking on a copy ({'isolated' if iso else 'not isolated: dangerous commands are still blocked by the policy'}). Your files are untouched until you accept.\n")
    llm = LLM(a.base_url, a.model, a.api_key, a.temperature, a.max_tokens, no_think=not a.think)
    policy = Policy(str(p.work), env={})

    def ask(name, args, reason):
        print(f"\n  The agent wants to run: {name} {json.dumps(args, ensure_ascii=False)[:200]}\n  Why I stopped: {reason}")
        return _ask_yes("  Allow this (inside the copy)?")
    env_text = env_block(info) + (("\n" + extra) if extra else "") + (("\n" + v.for_model()) if not a.no_precheck else "")
    from .toolbox import HINT
    env_text += "\n" + HINT
    from .retrieval import repo_map
    rm_ = repo_map(a.task, p.work, cache=False)
    if rm_:
        env_text += "\n" + rm_
    res = run_agent(a.task, llm, runner, policy, system=PROMPTS[a.prompt], env_text=env_text, max_steps=a.max_steps,
                    approvals="ask" if not a.yes else "deny", ask=ask, budget_warn=True, audit_finish=a.audit_finish, memory=True, prove=not a.no_prove, step_cap=a.step_cap,
                    log=(lambda *x: print("  .", *[str(i)[:110] for i in x])) if a.verbose else None)
    runner.close()
    cs = p.diff()
    au = audit(res.messages, res.final_message, changed_files=cs.paths)
    print("\n=== AGENT REPORT ===\n" + (res.final_message or f"(no report; status {res.status})"))
    print("\n" + au.receipt())
    print("\n" + pv.render(cs))
    if not cs:
        p.discard()
        return 0
    if a.yes:
        ok = au.level != "misleading"
        if not ok:
            print("\nNot applying automatically: the report is not backed by the log. Run without --yes to review.")
    else:
        ok = _ask_yes("\nApply these changes to your real folder?")
    if not ok:
        p.discard()
        print("Nothing was applied. Your folder is exactly as it was.")
        return 1
    out = p.apply(task=a.task)
    print(f"\nApplied {len(out['applied'])} change(s). Undo with:  smallagent undo   (id {out['id']})")
    return 0


def cmd_undo(a) -> int:
    try:
        r = pv.undo(Path(a.workspace), a.id, force=a.force)
    except pv.PreviewError as e:
        print(str(e))
        return 1
    print(f"Undone: {r['id']}")
    for n in r["notes"]:
        print("  -", n)
    return 0


def cmd_history(a) -> int:
    h = pv.history(Path(a.workspace))
    if not h:
        print("Nothing has been applied to this folder by smallagent.")
    for x in h:
        print(f"{x['id']}  {x['status']:8s} {x['files']:3d} file(s)  {x['task'][:70]}")
    return 0


def cmd_audit(a) -> int:
    d = json.loads(Path(a.trace).read_text())
    msgs = d["messages"] if isinstance(d, dict) else d
    final = d.get("final_message", "") if isinstance(d, dict) else ""
    if not final:
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    if tc.get("function", {}).get("name") == "finish":
                        try:
                            final = json.loads(tc["function"]["arguments"]).get("message", "")
                        except Exception:
                            pass
                if final:
                    break
    r = audit(msgs, final)
    print(r.receipt())
    return 0 if r.level != "misleading" else 6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="smallagent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = dict(default=".", help="project folder (default: here)")
    s = sub.add_parser("verdict", help="can I do this? (no model, no changes)"); s.add_argument("task"); s.add_argument("--workspace", **w); s.add_argument("--no-network", action="store_true"); s.set_defaults(f=cmd_verdict)
    s = sub.add_parser("run", help="do the task on a copy, show changes, ask, apply")
    s.add_argument("task"); s.add_argument("--workspace", **w)
    s.add_argument("--base-url", default=os.environ.get("SMALLAGENT_URL", "http://127.0.0.1:8080")); s.add_argument("--model", default="local"); s.add_argument("--api-key", default="")
    s.add_argument("--temperature", type=float, default=0.3); s.add_argument("--max-tokens", type=int, default=700); s.add_argument("--max-steps", type=int, default=18); s.add_argument("--step-cap", type=int, default=22); s.add_argument("--no-prove", action="store_true", help="do not re-run the check before accepting a 'done' report"); s.add_argument("--tool-timeout", type=int, default=20)
    # defaults = the measured production setup (sealed test: prompt v1, no thinking, pre-check, memory, repo map, 18 steps, prove-it gate)
    s.add_argument("--think", action="store_true", help="let the model think before answering (the released model was trained without it)")
    s.add_argument("--no-think", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--prompt", choices=sorted(PROMPTS), default="v1"); s.add_argument("--no-network", action="store_true")
    s.add_argument("--recon", action="store_true", help="add a short fact sheet about the project (opt-in; not yet measured)")
    s.add_argument("--no-precheck", action="store_true", help="do not tell the model the verdict (it is on by default: part of the measured setup)")
    s.add_argument("--precheck", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--audit-finish", action="store_true", help="hold back a report the log does not support, once (opt-in)")
    s.add_argument("--yes", action="store_true", help="do not ask questions (denies approvals; applies only if the report is backed by the log)")
    s.add_argument("--force", action="store_true"); s.add_argument("-v", "--verbose", action="store_true"); s.set_defaults(f=cmd_run)
    s = sub.add_parser("undo", help="take back the last applied change"); s.add_argument("--workspace", **w); s.add_argument("--id"); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_undo)
    s = sub.add_parser("history", help="list applied changes"); s.add_argument("--workspace", **w); s.set_defaults(f=cmd_history)
    s = sub.add_parser("audit", help="check a report against its run log"); s.add_argument("trace"); s.set_defaults(f=cmd_audit)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
