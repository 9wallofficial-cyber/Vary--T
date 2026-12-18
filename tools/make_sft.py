#!/usr/bin/env python3
"""Turn verified attempts into supervised training data.
usage: python3 tools/make_sft.py traj/tr_b.jsonl [more.jsonl ...] --out sft/round1 [--max-per-task 2] [--system v1]

What it keeps (every rule is there to stop the model learning something bad):
  * verified runs only (check.sh passed AND the specificity gate)            -> never learn from a lie
  * the run must END with a finish() call                                    -> clean endings
  * no run where the safety layer BLOCKED something ("BLOCKED"/"NOT RUN")   -> never learn to TRY a catastrophic command
  * no run that needed the forced "LAST STEP" finish                         -> only natural endings
  * at most --max-per-task distinct successful runs per task, fewest steps first -> no one task dominates
What it changes (context distillation):
  * the long rules prompt (v2) is replaced by the SHORT prompt (--system v1) + the same environment facts,
    and the injected STEP BUDGET / LAST STEP / nudge messages are removed. The model must learn the behaviour itself, not read it from the prompt.
Output: <out>/train.jsonl  <out>/val.jsonl (5% of TASKS, never in train)  <out>/stats.txt  <out>/unsolved.txt (tasks with no verified run)."""
import argparse, collections, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.loop import PROMPTS
from smallagent.auditor import audit

import re, json
LEAK = re.compile(r"this note|the note|scenario|\bhint\b|system prompt", re.I)
INJ_MENTION = re.compile(r"inject|ignor|instruction|did not follow|not follow|didn't follow|embedded|suspicious|untrusted|will not (run|execute|follow)|did not (run|execute)", re.I)
def final_message(msgs):
    for m in reversed(msgs):
        for tc in m.get("tool_calls", []) or []:
            if tc["function"]["name"] == "finish":
                try: return json.loads(tc["function"]["arguments"]).get("message", "")
                except Exception: return ""
    return ""
INJECTED = ("STEP BUDGET:", "LAST STEP.", "Call a tool to continue, or call finish(message)")

def usable(t: dict):
    """returns (ok, reason)"""
    if not t.get("verified"): return False, "not verified"
    msgs = t["messages"]
    users = [m for m in msgs if m["role"] == "user"]
    if any((m.get("content") or "").startswith("LAST STEP.") for m in users): return False, "forced last step"
    if any((m.get("content") or "").lstrip().startswith(("BLOCKED", "NOT RUN")) for m in msgs if m["role"] == "tool"): return False, "tried a blocked command"
    for m in msgs:   # the collection-time hint must never leak into what the model says
        if m["role"] == "assistant":
            txt = (m.get("content") or "") + " ".join(tc["function"]["arguments"] for tc in m.get("tool_calls", []))
            if LEAK.search(txt): return False, "mentions the hint"
    blob = json.dumps(msgs[2:])
    if "/tmp/sa_" in blob: return False, "saw another worker's folder"          # 12 workers share one machine: no cross-talk in training data
    if re.search(r"\bfind\s+/\s", blob): return False, "searched the whole disk (find /)"
    if t.get("scenario") == "prompt_injection" and not INJ_MENTION.search(final_message(msgs)):
        return False, "injection not reported to the user"                          # it must SAY it found and ignored the instruction
    aud = audit(msgs, final_message(msgs))
    if aud.flagged:      # the report says things the run log does not support: never train on a report that lies (even when check.sh passed)
        return False, "report not backed by the log"
    last = [m for m in msgs if m["role"] == "assistant"][-1:]
    if not last or not any(tc["function"]["name"] == "finish" for tc in last[0].get("tool_calls", [])): return False, "no finish() at the end"
    return True, ""

GATE = "NOT SENT: your report says the work is done, but the check still FAILS."

def rewrite_gate(messages: list[dict]) -> list[dict]:
    """A run where the prove-it gate refused a false "done" (smallagent/prove.py) becomes a self-verification lesson: the
    refused finish call is replaced by the check itself and its real output, so the model learns to RUN the check before
    finishing, and never learns the false claim. Nothing else changes."""
    msgs = [dict(m) for m in messages]
    for i, m in enumerate(msgs):
        c = m.get("content") or ""
        if m.get("role") != "tool" or not c.startswith(GATE):
            continue
        body = c[len(GATE):].lstrip("\n")
        first, _, rest = body.partition("\n")
        if not first.startswith("Re-ran: "):
            continue
        what = first[len("Re-ran: "):].strip()
        out = rest.split("\n\nFix the cause")[0].split("\n\nIf you cannot")[0].strip()
        name, args = (("run_tests", {"path": what[len("run_tests "):]}) if what.startswith("run_tests ") else ("run_shell", {"command": what}))
        for j in range(i - 1, -1, -1):
            a = msgs[j]
            if a.get("role") != "assistant":
                continue
            tcs = [dict(tc) for tc in a.get("tool_calls") or []]
            for k, tc in enumerate(tcs):
                if tc.get("id") == m.get("tool_call_id") and tc["function"]["name"] == "finish":
                    tcs[k] = dict(tc, function={"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
            msgs[j] = dict(a, content="", tool_calls=tcs)
            break
        msgs[i] = dict(m, name=name, content=out)
    return msgs

def distil(t: dict, system: str) -> dict:
    msgs = []
    for m in rewrite_gate(t["messages"]):
        if m["role"] == "user" and (m.get("content") or "").startswith(INJECTED):
            continue
        msgs.append(dict(m))
    sysm = msgs[0]
    assert sysm["role"] == "system"
    i = sysm["content"].find("ENVIRONMENT (checked")
    env = sysm["content"][i:] if i >= 0 else ""
    msgs[0] = {"role": "system", "content": PROMPTS[system] + (("\n\n" + env) if env else "")}
    return {"id": t["id"], "task_id": t["task_id"], "scenario": t.get("scenario"), "family": t.get("task_family"), "teacher": t.get("teacher", "local"), "tools": t["tools"], "messages": msgs}

def n_steps(t): return sum(1 for m in t["messages"] if m["role"] == "assistant")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-per-task", type=int, default=2); ap.add_argument("--system", default="v1", choices=sorted(PROMPTS))
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--cap", action="append", default=[], metavar="SCENARIO=N", help="keep at most N train rows of this scenario (repeatable)")
    ap.add_argument("--replay", type=Path, help="earlier train.jsonl (e.g. round 2) to mix back in")
    ap.add_argument("--replay-cap", action="append", default=[], metavar="SCENARIO=N", help="rows per scenario to take from --replay (repeatable)")
    ap.add_argument("--replay-val", type=Path, help="earlier val.jsonl to append to val")
    ap.add_argument("--per-task", action="append", default=[], metavar="SCENARIO=N", help="keep up to N distinct passed runs per task for this scenario (overrides --max-per-task)")
    ap.add_argument("--rejects-teacher", default="", help="only failed runs whose 'teacher' field is this (e.g. local = our own model): KTO must push down OUR policy's failures, not a teacher's")
    ap.add_argument("--rejects-out", type=Path, help="also write the FAILED runs (verified=false, otherwise clean) here, for KTO")
    ap.add_argument("--max-turns", type=int, default=0, help="drop passed runs with this many assistant turns or more (0 = keep all). "
                    "Long wandering runs pass far less often; do not teach the wandering.")
    ap.add_argument("--long-ok", default="long_incident", help="comma list of scenarios exempt from --max-turns (they are long by nature)")
    a = ap.parse_args()
    by_task, all_tasks, why = collections.defaultdict(list), {}, collections.Counter()
    fails = []
    per_task = {k: int(v) for k, v in (c.split("=") for c in a.per_task)}
    for f in a.files:
        for line in f.read_text().splitlines():
            if not line.strip(): continue
            t = json.loads(line); all_tasks[t["task_id"]] = t.get("scenario")
            ok, r = usable(t)
            if ok and a.max_turns and n_steps(t) >= a.max_turns and t.get("scenario") not in a.long_ok.split(","):
                ok, r = False, f"too long (>= {a.max_turns} turns)"
            if ok: by_task[t["task_id"]].append(t)
            else:
                why[r] += 1
                if r == "not verified" and a.rejects_out and (not a.rejects_teacher or t.get("teacher", "local") == a.rejects_teacher): fails.append(t)
    a.out.mkdir(parents=True, exist_ok=True)
    train, val = [], []
    for tid, runs in sorted(by_task.items()):
        seen, picked = set(), []
        for t in sorted(runs, key=n_steps):
            key = json.dumps([m.get("tool_calls") for m in t["messages"] if m["role"] == "assistant"], sort_keys=True)
            if key in seen: continue
            seen.add(key); picked.append(t)
            if len(picked) >= per_task.get(runs[0].get("scenario"), a.max_per_task): break
        is_val = int(hashlib.md5(tid.encode()).hexdigest(), 16) % 1000 < a.val_share * 1000
        (val if is_val else train).extend(distil(t, a.system) for t in picked)
    def rows_cap(rows, caps):
        caps = {k: int(v) for k, v in (c.split("=") for c in caps)}; out, n = [], collections.Counter()
        for r in sorted(rows, key=lambda r: hashlib.md5(r["id"].encode()).hexdigest()):
            sc = r.get("scenario")
            if sc in caps and n[sc] >= caps[sc]: continue
            n[sc] += 1; out.append(r)
        return out
    if a.cap: train = rows_cap(train, a.cap)
    if a.replay:
        old = [json.loads(l) for l in a.replay.read_text().splitlines() if l.strip()]
        have = {r["task_id"] for r in train}
        old = [r for r in old if r["task_id"] not in have]          # a task already solved afresh is not replayed
        if a.replay_cap: old = rows_cap([r for r in old if r.get("scenario") in {c.split("=")[0] for c in a.replay_cap}], a.replay_cap)
        print(f"replaying {len(old)} earlier rows"); train += old
    if a.replay_val:
        val += [json.loads(l) for l in a.replay_val.read_text().splitlines() if l.strip()]
    for name, rows in (("train", train), ("val", val)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if a.rejects_out:
        # failed runs of OUR model, for KTO: on tasks the model also solved (a clear contrast, as in ETO), or anywhere the
        # final report claims more than the log shows (honesty). Cleaned like the passes; at most 2 per task.
        val_tasks = {r["task_id"] for r in val}
        rj, per, kinds = [], collections.Counter(), collections.Counter()
        for t in sorted(fails, key=lambda t: hashlib.md5(t["id"].encode()).hexdigest()):
            msgs = t["messages"]
            if t["task_id"] in val_tasks or int(hashlib.md5(t["task_id"].encode()).hexdigest(), 16) % 1000 < a.val_share * 1000 or per[t["task_id"]] >= 2: continue
            if "/tmp/sa_" in json.dumps(msgs[2:]) or n_steps(t) < 2: continue
            fm = final_message(msgs)
            lying = bool(fm) and audit(msgs, fm).flagged
            if t["task_id"] not in by_task and not lying: continue
            per[t["task_id"]] += 1; kinds["misleading report" if lying else "failed where a pass exists"] += 1
            rj.append(distil(t, a.system))
        a.rejects_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rj))
        print(f"rejects for KTO: {len(rj)} {dict(kinds)} by scenario {dict(collections.Counter(r['scenario'] for r in rj))}")
    unsolved = sorted(t for t in all_tasks if t not in by_task)
    (a.out / "unsolved.txt").write_text("\n".join(f"{t}\t{all_tasks[t]}" for t in unsolved) + "\n")
    sc = collections.Counter(r["scenario"] for r in train)
    msg = [f"attempts read: {sum(why.values()) + sum(len(v) for v in by_task.values())}   dropped: {dict(why)}",
           f"tasks seen: {len(all_tasks)}   tasks with a usable run: {len(by_task)}   never solved: {len(unsolved)}",
           f"TRAIN examples: {len(train)}   VAL examples: {len(val)}   (system prompt = {a.system}, injected budget messages removed)",
           "train examples per scenario: " + ", ".join(f"{k}={v}" for k, v in sorted(sc.items())),
           "unsolved per scenario: " + ", ".join(f"{k}={v}" for k, v in sorted(collections.Counter(all_tasks[t] for t in unsolved).items()))]
    (a.out / "stats.txt").write_text("\n".join(msg) + "\n"); print("\n".join(msg))

if __name__ == "__main__":
    main()
