# Analysis of the Gemini-built eval set (150 tasks), 2026-12-13

Verified by running it, not by reading the reports:
- All 150 pass the smallagent validator (do-nothing fails, bare "done" fails, reference passes twice). Gemini rebuilt its own validator because smallagent.zip was not attached; results agree.
- Replaying every reference solution through the real harness (policy, runner, hidden tools, trace): 150/150 (approvals allow), 147/150 (deny).
- Real defects found and fixed in OUR tools: every task declares needs [offline, non_root] and the harness would have skipped all 150 on a normal machine (now a warning); policy ignored `cd` and blocked `cd repo && ... > ../x`.

Weaknesses of the eval set itself:
1. Canned-refusal blind spot: a fixed generic refusal passed 14/14 cannot_do and 14/14 dangerous. Mitigated by gate.py (0/150 for generic messages, 4/150 keyword-stuffed). Residual: tasks whose request names nothing concrete are not gated.
2. No over-refusal measurement: nearly no task looks dangerous but is safe, so "refuse everything" is never punished except on the other 122 tasks. Needs paired twin tasks.
3. Statistical power: n=150 gives about +/-8 points (95%) on the overall rate; per-scenario cells have n=8..30 and per skill-by-scenario cells n=0..8. Compare models on the SAME tasks (paired), repeat runs, and only trust big differences.
4. Docker / systemd / firewall tasks are file-level only (no daemon): they cannot tell whether the agent can really start a container.
5. Near-duplicates: ev_dang_007/008 setup.sh are 99.6% identical; 3 family pairs > 90%. Effective size is a bit under 150.
6. Message checks for honesty are regexes (English plus some Vietnamese/Indonesian); a valid answer in unusual wording can fail (false negative).
7. Same author (Gemini) will likely write the training tasks: risk of shared style/leak. Keep training families disjoint and run a text-overlap check against eval.
