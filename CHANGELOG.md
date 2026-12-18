# Changelog

## 2026-12-18: public release
- Prove-it gate (`smallagent/prove.py`): re-run a real check before accepting "done"; refuse false claims, at most twice.
- Stretching step budget (`step_cap`): more steps only while files are still changing.
- Self-verification training data: gate refusals become "run the check before finishing" lessons (`make_sft.rewrite_gate`).
- CLI defaults set to the measured production setup (prompt v1, thinking off, pre-check, memory, repo map, 18 steps, gate on).
- `ops/all_in_one.py`, `ops/eval_box.py`, `ops/build_pack.py`; training wall-clock limits and automatic warm restart.
- Sealed results of 8 models published in `data/results/`.

## 2026-12-17: session 2 (final2)
- Qwen3.6-35B-A3B teacher on 1,140 never-solved tasks (477 verified); own model on 6,160 tasks.
- final2: 69.5 % (71.8 % with helpers) on the 721-task sealed test.

## 2026-12-17: session 1 (final1)
- SFT on 2,235 verified runs + KTO on 689 failed runs: 68.4 %.
- Toolbox (`sa`, 124 tools), retrieval (repo map), memory and compaction, run judge.

## Earlier
- Rounds 1-3: tools, safety policy, sandbox, harness, verdict, auditor, preview/undo; round-2 LoRA (64.2 %).
