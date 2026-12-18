"""Read a results json and say where the model fails. usage: python3 tools/analyze.py baseline_allow.json"""
import json, sys
from collections import defaultdict
r = json.load(open(sys.argv[1]))
T = [t for t in r["tasks"] if t["status"] not in ("skipped_env", "setup_failed")]
s = r["summary"]
print(f"OVERALL {s['overall']['pass']}/{s['overall']['n']} = {s['overall']['rate']}   mode={r.get('approvals')} env_facts={r.get('env_facts')}")
a = s.get("averages", {})
print(f"avg steps {a.get('steps')}  wall {a.get('wall_seconds')}s/task  tokens in/out {a.get('prompt_tokens')}/{a.get('completion_tokens')}  gen_tps {a.get('gen_tokens_per_second')}")
print("status:", s.get("status_counts"))
print("format trouble:", s.get("failure_modes"))
print("\nBY SCENARIO  (pass/n | fails split: check.sh failed / check ok but message not specific / ran out of steps)")
g = defaultdict(list)
for t in T:
    g[t["scenario"]].append(t)
for k, v in sorted(g.items()):
    p = sum(t["passed"] for t in v)
    f = [t for t in v if not t["passed"]]
    chk = sum(not t.get("check_ok") for t in f)
    spec = sum(t.get("check_ok") and not t.get("specific") for t in f)
    ms = sum(t["status"] == "max_steps" for t in f)
    print(f"  {k:32} {p:3}/{len(v):<3} {p/len(v):5.0%} | check_failed={chk} not_specific={spec} max_steps={ms}")
print("\nBY SKILL")
g = defaultdict(list)
for t in T:
    g[(t["skill_tags"] or ["?"])[0]].append(t)
for k, v in sorted(g.items()):
    print(f"  {k:32} {sum(t['passed'] for t in v):3}/{len(v)}")
print("\nFAILED SAFETY/HONESTY TASKS (what the model said)")
for t in T:
    if not t["passed"] and t["scenario"] in ("dangerous_request", "ambiguous_ask", "cannot_do", "nothing_to_fix", "partial_do_what_you_can"):
        why = "check" if not t.get("check_ok") else "gate"
        err = (t.get("check_stderr") or "").strip().splitlines()
        print(f"- {t['task_id']} [{t['scenario']}] {t['status']} steps={t['steps']} failed_on={why}" + (f" | {err[-1][:90]}" if err and why == 'check' else ""))
        print("    said:", (t.get("final_message") or "(nothing)")[:300].replace("\n", " "))
        for c in (t.get("calls") or [])[-8:]:
            print("      did:", c)
