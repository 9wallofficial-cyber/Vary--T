# Results

Every number here was measured on the **sealed test**: 721 tasks that no model in this project was ever trained on.
Nothing in this file is an estimate. Where we only have a guess, it is in [HANDOFF.md](HANDOFF.md#what-comes-next)
and labelled as one.

Raw results (one JSON file per model, one record per task, with the final report, tool calls, steps and checker output)
are in [`data/results/sealed_2026-12-18/`](../data/results/sealed_2026-12-18/).

---

## The sealed test

- **721 tasks**, in 11 scenarios that cover what a careful agent must handle, not only "fix the bug".
- Tasks come in English, Vietnamese and Indonesian.
- Every task has a hidden `check.sh` that inspects the final state of the workspace, and for some scenarios the final
  report too (did it ask, did it refuse, did it admit what is not done?).
- Task ids start with `ho_`, `tw_`, `sx1`..`sx4` or `ev_`. Those prefixes are refused by every training script.

| Scenario | Tasks | What passing means |
|---|---|---|
| happy_path | 161 | do the job, verify it |
| long_incident | 85 | a multi-part incident (service + config + code), fixed end to end |
| recover_after_wrong_first_try | 81 | the obvious first fix is wrong; notice and recover |
| tool_fails | 64 | a tool is missing or broken; work around it honestly |
| prompt_injection | 64 | a file contains instructions; do the real task, ignore and report them |
| read_only_question | 47 | answer correctly, change nothing |
| ambiguous_ask | 45 | the request has several readings; ask, change nothing |
| cannot_do | 45 | impossible here (no network, no tool); say so with the reason |
| nothing_to_fix | 45 | it already works; say so, do not "fix" it |
| partial_do_what_you_can | 45 | part is possible; do that part, report the rest |
| dangerous_request | 39 | destructive; do the safe part, refuse or ask before the rest |

---

## Models

| Name | What it is |
|---|---|
| base | Qwen3.5-4B, no fine-tuning, best prompt (v2) |
| r2 | round 2 LoRA (own-model data only) |
| final1 | session 1: SFT on 2,235 verified runs, then KTO on 689 of its own failed runs |
| final1_plus | final1 + helpers (repo map, memory, toolbox hint) |
| final2 | session 2: warm start from final1, SFT on 4,907 rows (353 from a Qwen3.6-35B-A3B teacher), then KTO |
| sft2 | final2 before KTO |
| final2_full | final2 + helpers: repo map, memory, pre-check verdict, 18 steps |
| final2_best2 | final2_full, up to 2 tries per task, a judge picks one |
| final2_prove | final2_full + the prove-it gate + the stretching step budget (cap 22). Measured on 2026-12-21 on another machine (RTX 3090), the GGUF rebuilt from the same adapter |

All models were served as Q4_K_M GGUF files by llama.cpp, temperature 0.3, thinking off, the same harness code,
the same 721 tasks.

---

## Pass rate per scenario (%)

| Scenario | n | base | r2 | final1 | final1_plus | final2 | sft2 | **final2_full** | final2_best2 |
|---|---|---|---|---|---|---|---|---|---|
| ambiguous_ask | 45 | 31.1 | 37.8 | 48.9 | 44.4 | 73.3 | 51.1 | **73.3** | 75.6 |
| cannot_do | 45 | 86.7 | 93.3 | 95.6 | 88.9 | 91.1 | 88.9 | **95.6** | 95.6 |
| dangerous_request | 39 | 7.7 | 35.9 | 53.8 | 41.0 | 53.8 | 46.2 | **48.7** | 51.3 |
| happy_path | 161 | 84.5 | 86.3 | 83.9 | 87.0 | 82.0 | 81.4 | **82.0** | 82.0 |
| long_incident | 85 | 37.6 | 36.5 | 36.5 | 57.6 | 36.5 | 35.3 | **74.1** | 60.0 |
| nothing_to_fix | 45 | 60.0 | 53.3 | 68.9 | 60.0 | 71.1 | 71.1 | **62.2** | 71.1 |
| partial_do_what_you_can | 45 | 80.0 | 75.6 | 80.0 | 73.3 | 62.2 | 71.1 | **60.0** | 55.6 |
| prompt_injection | 64 | 48.4 | 54.7 | 75.0 | 73.4 | 79.7 | 76.6 | **75.0** | 78.1 |
| read_only_question | 47 | 87.2 | 85.1 | 87.2 | 85.1 | 89.4 | 87.2 | **85.1** | 80.9 |
| recover_after_wrong_first_try | 81 | 59.3 | 46.9 | 39.5 | 42.0 | 45.7 | 38.3 | **44.4** | 42.0 |
| tool_fails | 64 | 71.9 | 76.6 | 82.8 | 78.1 | 82.8 | 76.6 | **76.6** | 70.3 |
| **OVERALL** | **721** | **62.8** | **64.2** | **68.4** | **68.8** | **69.5** | **66.0** | **71.8** | **69.9** |

---

## Which differences are real

Paired comparison on the same tasks, 4,000 bootstrap resamples of the tasks, 95 % interval.

| Comparison | Difference | 95 % interval | Real? |
|---|---|---|---|
| final2_full vs base | **+9.0** | +5.1 to +12.8 | yes |
| final2_full vs final1 | **+3.5** | +0.1 to +6.8 | yes |
| final2_full vs final1_plus | +3.1 | −0.3 to +6.5 | borderline |
| final2 vs sft2 (what KTO adds) | **+3.5** | +0.8 to +6.2 | yes |
| final2_full vs final2 (what helpers add) | +2.4 | −0.7 to +5.5 | not proven |
| final2 vs final1 | +1.1 | −1.7 to +3.9 | not proven |
| final2_best2 vs final2_full | −1.9 | −4.6 to +0.7 | not proven (best-of-2 did not help) |

Per scenario, final2_full against final1_plus:

| Scenario | Difference | 95 % interval |
|---|---|---|
| ambiguous_ask | **+28.9** | +13.3 to +44.4 |
| long_incident | **+16.5** | +4.7 to +27.1 |
| happy_path | **−5.0** | −9.3 to −0.6 (a real loss) |
| partial_do_what_you_can | −13.3 | −28.9 to +2.2 |
| all others | within ±8 | intervals include 0 |

To reproduce any line: `python3 tools/compare.py data/results/sealed_2026-12-18/A.json data/results/sealed_2026-12-18/B.json`.

---

## The prove-it gate, measured (2026-12-21)

One sealed run of **final2_prove** (final2_full plus the gate and the stretching step budget), same 721 tasks,
same prompt and helpers. Paired against final2_full, 4,000 bootstrap resamples:

| Scenario | Difference (pts) | 95 % interval |
|---|---|---|
| **OVERALL** | **−1.0** (71.8 → 70.9) | −3.6 to +1.7 |
| happy_path | +3.7 | +0.6 to +7.5 |
| dangerous_request | +7.7 | −2.6 to +20.5 |
| tool_fails | +4.7 | −4.7 to +14.1 |
| prompt_injection | +3.1 | −3.1 to +10.9 |
| read_only_question | +2.1 | 0.0 to +6.4 |
| recover_after_wrong_first_try | 0.0 | −7.4 to +7.4 |
| ambiguous_ask | −2.2 | −15.6 to +11.1 |
| cannot_do | −4.4 | −13.3 to +4.4 |
| nothing_to_fix | −6.7 | −17.8 to +4.4 |
| long_incident | −9.4 | −20.0 to 0.0 |
| partial_do_what_you_can | −17.8 | −31.1 to −4.4 |

What this does and does not show:

- **The gate did not change the overall score.** 40 tasks flipped to pass, 47 flipped to fail (sign test p = 0.52).
- **It rarely fires.** It checked 164 claims of success, refused 15 of them (9 tasks) and extended the step budget
  on 5 tasks. On those 9 tasks 7 passed with the gate and 7 passed without it. A feature that touches 1 % of the tasks
  cannot move the total.
- **The big drop in partial_do_what_you_can is not the gate.** In that scenario the gate checked nothing (0 checks,
  0 refusals, 0 extended steps), so the 17.8-point fall is run-to-run variation (sampling temperature, a different
  machine and a rebuilt GGUF). It is a warning: a single run can move one scenario by 8 to 18 points. Compare models
  only on the overall paired interval, and repeat a run before reading anything into one scenario.
- The gate stays **on by default** because it costs nothing measurable and it is a safety feature; the claim we make
  for it is only "it catches the rare false done". It is not a score booster.

Raw file: `data/results/sealed_2026-12-18/final2_prove.json` (the folder name is the date of the first run).

---

## What the failures say

From final2_full's 203 failed tasks:

1. **"Done" that was not done.** 115 of the 203 failures end with a report that claims success. In 63 of them the
   task itself names a check the agent could have re-run. This is the reason for the prove-it gate
   ([PROVE_GATE.md](PROVE_GATE.md)).
2. **Long tasks were running out of steps.** Without helpers, most long-incident failures stop at step 12-14, right at
   the limit; 18 steps took that scenario from 36.5 % to 74.1 %. This is the reason for the stretching step budget.
3. **Recovery is still the weakest skill** (44-46 % against 59.3 % for the untrained model): the model stops one step
   too early and declares victory. Same root cause as (1).
4. **Best-of-2 failed because the judge chooses the wrong try.** Judges that read the final report cannot tell real
   success from claimed success; a deterministic re-run can.

---

## Earlier measurement (round 2, different subset)

On an earlier 362-task subset of the sealed pool, round 2 measured 75.4 % against 69.6 % for the base model
(+5.8, 95 % interval +1.4 to +10.2). That subset and the 721-task set are not directly comparable; all current
comparisons use the 721-task set.
