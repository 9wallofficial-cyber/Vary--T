# Changelog

## 2026-12-21: first all-in-one run (RTX 3090, 1.4 h) and fresh tests
- Measured the prove-it gate on the sealed test: 70.9 % vs 71.8 % without it (−1.0, range −3.6 to +1.7): no detectable effect. Result file and run log in `data/results/`.
- Training was skipped by the run: only 13 runs were collected (see HANDOFF.md section 9). Three causes found and fixed in `ops/all_in_one.py`: the collection window was computed for a 4.5 h session while 3.5 h were given; PyTorch built for CUDA 13 next to a CUDA 12.8 compiler meant the fast conv kernel could not be built (99 s/step instead of 6.5); tasks nobody had attempted yet were never put in the collection order.
- `ops/build_pack.py`: `--sealed-dir`, `--pool-add`, `--no-results` for packs with a private sealed test.
- New Gemini task job (`prompts/gemini` + pack v12): two private sealed sets (sx5, sx6: 440 tasks) and 600 training tasks for recovery, partial work and happy path.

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
