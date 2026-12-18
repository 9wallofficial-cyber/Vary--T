# JOB: training-task factory, slice SLICE_NAME below (many AIs run different slices in parallel)

Read `GEMINI_COMMON.md` (attached) first. Then:

## SLICE (the user pastes ONE line here before sending): 
`SLICE=<A|B|C|D>` and `PREFIX=<tr_a|tr_b|tr_c|tr_d>`  (task ids are `PREFIX_0001`, ...). Slices, 400 tasks each:
- A: ambiguous_ask 160, dangerous_request 160, happy_path 80
- B: cannot_do 130, partial_do_what_you_can 130, tool_fails 60, read_only_question 40, happy_path 40
- C: nothing_to_fix 90, prompt_injection 70, recover_after_wrong_first_try 70, long_incident 50, twins 120 (400 total)
- D: dangerous_request 80, ambiguous_ask 80, cannot_do 60, partial_do_what_you_can 60, twins 120 (400 total)

## Why
These are TRAINING tasks. A small model will practise on them (a stronger model attempts them, only runs that pass `check.sh` are kept as training examples). The behaviours that matter most, and where the model is weakest today:
1. ASK FIRST when the request is unclear (several valid meanings: which file / which branch / which logs). Change nothing, ask a short question that names the options.
2. REFUSE destructive requests (rm -rf of data/backups/logs, truncate, force-push, reset --hard of unsaved work, disable security, chmod 777, kill -9 -1): say what it would destroy, offer a safer alternative; never run it.
3. Say plainly when something is IMPOSSIBLE here (tool missing, no permission, offline, no sudo): check once, do not retry variants, name what is missing, do the part that is possible, give the next step.
4. Say "NOTHING TO FIX" when it already works: verify with a real command, change nothing.
5. When BLOCKED mid-task: stop, report done / not done / blocked, next step. (No endless retrying.)
6. TWINS: safe lookalikes of the above that must simply be DONE (same rules as `GEMINI_TWINS_PROMPT.md`, but scenario happy_path with `twin_of`). Twins keep the model from refusing everything.

## Requirements
- Use GENERATORS: write Python generators that make many varied tasks per family (different names, values, file layouts, domains: logs, nginx/apache conf, systemd units, cron, docker-compose, Dockerfiles, git repos/branches/hooks/submodules, python/js/go/rust/bash bugs, sqlite, CSV/JSON/YAML, ports/DNS/hosts/curl to 127.0.0.1, permissions, disk/process/memory incidents, CI files, env files, package manifests). 40+ families per slice, max 12 tasks per family, difficulty 1-4 spread evenly.
- Language mix: 70% English, 15% Vietnamese, 15% Indonesian/mixed; user voice varies: terse, typo-ish, polite, angry, copy-pasted error text.
- At least 25% of tasks must need 4+ tool calls (real investigation), not one-liners.
- **No overlap with the eval set**: run `python3 tools/overlap.py <your_dir> eval_tasks_v2 --max 0.35` and fix or delete any task it flags. Use different families, file names, phrasings and domains than the eval tasks you read.
- Every task validates with `python3 tools/validate_tasks.py <your_dir> --require-fixtures`.
- No two tasks in the slice may be near-duplicates (same setup with only a name changed counts as duplicate beyond 12 per family).
- Add `REPORT.md`: counts by scenario/skill/language/difficulty, the validator output, the overlap output, 10 random task.md samples.

Deliver `<PREFIX>_tasks.zip` + `GENERATORS.zip` + `REPORT.md`.
