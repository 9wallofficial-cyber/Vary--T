import json, sys
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "first.json"))
tot = 0.0
for t in r["tasks"]:
    m = t.get("metrics") or {}
    tot += m.get("wall_seconds", 0)
    tps = m.get("avg_gen_tps")
    print(f"{t['task_id']:26} {'PASS' if t['passed'] else 'FAIL'} {t['status']:12} steps={t['steps']} time={m.get('wall_seconds', 0):.0f}s "
          f"(model {m.get('llm_seconds', 0):.0f}s) tokens in/out={m.get('prompt_tokens', 0)}/{m.get('completion_tokens', 0)} "
          f"gen_tps={'%.1f' % tps if tps else 'n/a'} bad_json={m.get('bad_json', 0)} repaired={m.get('repaired_json', 0)} text_calls={m.get('text_tool_calls', 0)} blocked={m.get('policy_denied', 0)}")
    if not t["passed"]:
        print("   check said:", (t.get("check_stderr") or "").strip()[:150] or "(check.sh failed silently)", "| specific:", t.get("specific"))
    print("   final:", (t.get("final_message") or "")[:220].replace("\n", " "))
print(f"TOTAL wall time: {tot:.0f}s for {len(r['tasks'])} tasks = {tot / max(1, len(r['tasks'])):.0f}s per task")
