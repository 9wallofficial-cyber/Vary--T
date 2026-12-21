# Vary-T handoff

You are taking over Vary-T. This document is meant to be enough on its own: what the project is, why it is built the
way it is, every part of the code, how the model was made, where every file is, what is unfinished, and what to do
next. Read it top to bottom once (about 30 minutes); after that, use the table of contents.

1. [The project in one page](#1-the-project-in-one-page)
2. [Design rules](#design-rules)
3. [Your first hour](#3-your-first-hour)
4. [Architecture: the agent](#4-architecture-the-agent)
5. [Every file](#5-every-file)
6. [How the model is made](#6-how-the-model-is-made)
7. [History and measured results](#7-history-and-measured-results)
8. [Artifacts outside git](#artifacts-outside-git)
9. [The run in progress at handoff](#9-the-run-in-progress-at-handoff)
10. [What comes next](#what-comes-next)
11. [Known limits and open problems](#11-known-limits-and-open-problems)
12. [Glossary](#12-glossary)

---

## 1. The project in one page

**Goal.** A coding and DevOps agent that runs **offline on a small machine** (4 GB of GPU or system memory), is
**honest** about what it can and cannot do, and is **safe**: it never acts on real files without showing you first.
It is both a product and a research project; the research claim is that a 4B model with the right harness and the
right training data becomes a trustworthy small agent, and every claim is measured on a sealed test.

**What exists.**
- The agent (`smallagent/`): a loop around one model and six tools, with a safety policy, sandbox, preview/apply/undo,
  a code-only "can I do this?" verdict, a report auditor, a prove-it gate, retrieval, memory and a 124-tool toolbox.
  Standard-library Python, 439 tests.
- The model: Qwen3.5-4B fine-tuned with LoRA (r=16) in three main rounds. Best measured: **71.8 %** on the 721-task
  sealed test (untrained base: 62.8 %).
- A data factory: 8,465 validated training tasks, a 721-task sealed test, about 13,000 recorded agent runs.
- One-command GPU sessions (`ops/`) that collect data, train, test and package on a cheap rented GPU.

**Stack.** llama.cpp (`llama-server`) serves the model as a Q4_K_M GGUF file. Training uses Unsloth + Transformers
(bf16 LoRA), then a small KTO pass written for this project (`train/kto.py`). Everything else is plain Python 3.10+.

---

## Design rules

These rules shaped every decision. Keep them unless you have measured a reason not to.

1. **Code decides what code can decide.** Safety, "is this possible here?", "did the report tell the truth?", "did the
   check pass?" are answered by deterministic code, not by asking the model.
2. **Fixed tool interface.** Six tools, fixed names and arguments: `run_shell`, `read_file`, `write_file`,
   `search_files`, `run_tests`, `finish`. The model was trained on exactly these. Repairs for small-model mistakes
   (about 80 tool-name and 70 argument aliases) happen *before* the policy sees a call (`tools.canonical_call`).
3. **Show first, apply second, undo always.** The agent works in a copy; the person sees a diff and decides.
4. **Never fake "done".** A success report must be backed by the run log (auditor) and by a passing check (prove-it).
5. **Honest stopping.** Ask when unclear, refuse destructive steps without confirmation, say "nothing to fix" when
   nothing is broken, say "cannot" with the reason.
6. **Measured, or it does not ship.** Every behaviour that changes the default is measured on the sealed test against
   the previous default, same tasks, same flags. Only measured numbers go in docs or papers.
7. **Data hygiene.** The sealed test is never trained on. Only checker-verified runs become training examples. No
   training text from Claude or Gemini (see [DATA.md](DATA.md)).

---

## 3. Your first hour

```bash
git clone https://github.com/9wallofficial-cyber/Vary--T.git && cd Vary--T
pip install pytest && python3 -m pytest -q tests   # 439 tests, ~30 s, no GPU, no model
python3 tools/validate_tasks.py examples/tasks # the task format and the anti-cheat checks
python3 -m smallagent verdict "fix add() in calc.py, run the tests, then push to origin"   # the code-only verdict
python3 tools/compare.py data/results/sealed_2026-12-18/final1.json data/results/sealed_2026-12-18/final2_full.json
```

Then, with a model (download `smallagent-4b-Q4_K_M.gguf` from Releases):

```bash
llama-server -m smallagent-4b-Q4_K_M.gguf --jinja -c 16384 -np 2 --port 8080
mkdir /tmp/demo && cd /tmp/demo && printf 'def add(a, b):\n    return a - b\n' > calc.py
python3 -m smallagent run "fix add() in calc.py" --workspace /tmp/demo -v
```

Read next, in this order: [RESULTS.md](RESULTS.md), [PROVE_GATE.md](PROVE_GATE.md), [TOOLS.md](TOOLS.md),
[OPERATIONS.md](OPERATIONS.md), [DATA.md](DATA.md).

---

## 4. Architecture: the agent

```
cli.py  run "task"
  |-- envprobe.py   facts the model cannot guess: user, root?, online?, docker?, tools installed
  |-- verdict.py    DO / PARTLY / CANNOT / ASK / CONFIRM, from code (shown to the model as the "pre-check")
  |-- retrieval.py  repo map: the files most relevant to the task (BM25 + imports + path literals)
  |-- preview.py    copy the project into a work folder
  |
  `-- loop.py  run_agent(): up to N steps
        each step:  llm.py -> model -> tool calls
                    tools.canonical_call()   repair names/arguments
                    policy.py                allow / approve (ask a human) / deny
                    tools.py                 execute in the sandbox (bubblewrap, or plain on throw-away machines)
                    redact.py                hide secrets in tool output
                    memory.py                progress ledger; compaction when the context is full
        budget:     warning 3 steps before the limit; stretches (step_cap) while files are still changing
        finish:     prove.py re-runs a real check; auditor.py (optional) checks the report against the log
  |
  |-- auditor.py    final report vs log: unbacked claims marked [!!]
  `-- preview.py    diff, "look twice" list (secrets, .env, deleted .git, symlinks out), apply with journal, undo
```

The harness (`harness.py`) runs the same loop over task folders, scores each with the task's hidden `check.sh`, and
writes results and trajectories. Its flags turn helpers on and off so each can be measured:
`--prompt v1|v2 --budget-warn --repo-map --memory --precheck --toolbox-hint --prove --step-cap N --attempts N
--max-steps N --temperature T --runs N --hints (collection only) --traj-out FILE --resume --link-order`.

**The measured production setup** (CLI defaults): prompt v1, thinking off, budget warning, memory, repo map, pre-check,
18 steps, step cap 22, prove-it gate on.

---

## 5. Every file

### `smallagent/` (the agent; standard library only)

| File | Role |
|---|---|
| `cli.py` | The command a person types: `verdict`, `run`, `history`, `undo`, `audit`. |
| `loop.py` | The agent loop: JSON repair, text tool-call recovery, context budget, step budget, prove-it gate, honest stop. |
| `tools.py` | The 6 tools and the runners (plain, bubblewrap). Output formats match the training data exactly. |
| `policy.py` | Allow / approve / deny for every call, before it runs (138+ command cases tested). |
| `prove.py` | Prove-it gate: pick a real check, re-run it, refuse a false "done". |
| `verdict.py` | Grounded verdict before acting: DO / PARTLY / CANNOT / ASK / CONFIRM with the missing piece named. |
| `auditor.py` | Compares the final report with the log (tests pass? deleted? pushed? committed?). |
| `preview.py` | Work on a copy, show the diff, apply with a journal, undo (also restores deleted files and `.git`). |
| `envprobe.py` | Machine facts for the system prompt. |
| `recon.py` | Optional "sleuth" fact sheet about the project (unsaved git work, how tests run, files to handle with care). |
| `retrieval.py` | Repo map: code-aware BM25, AST chunks, import and path links, cached in `.sa/index.json`. |
| `memory.py` | Progress ledger from the log; compaction to 60 % of the budget that keeps the facts. |
| `errfocus.py` | Finds the few lines that matter in long failing output (pytest, unittest, tracebacks, compilers, shell). |
| `select.py` | Judges a run from its own log (fitted on 4,711 runs); used for multi-try selection. |
| `toolbox.py`, `bin/sa` | `sa`: 124 small exact tools behind one command (edit, search, git, json/yaml, undo journal ...). |
| `harness.py` | Runs models over task folders, scores with `check.sh`, writes results and trajectories. |
| `llm.py` | Minimal OpenAI-compatible client; retries, context-error handling, prompt caching for local servers. |
| `gate.py` | Specificity gate: a refuse/ask/"nothing to fix" only counts if it names something real. |
| `hints.py` | Scenario hints used only while collecting training data (removed from training rows). |
| `jsonrepair.py`, `redact.py` | JSON repair for tool arguments; secret redaction (vendored from an earlier project, unchanged). |

### `train/`

| File | Role |
|---|---|
| `train_sft.py` | LoRA SFT (Unsloth, bf16, r=16, alpha=16), then optional KTO in the same process. Resumes from checkpoints. Supports `--warm-from` (start from an earlier adapter), wall-clock limits (`/work/STOP_AT`), and an automatic warm restart when training from scratch would not finish in time (`/work/AUTO_INIT`). |
| `kto.py` | KTO on trajectories: passed runs desirable, our own failed runs undesirable; reference scored once; drift guard. |
| `sft_data.py` | Turns a conversation into tokens and labels; only the assistant's own turns are trained. |
| `preflight.py` | Shows what the model will be trained on. |

### `tools/` (data)

| File | Role |
|---|---|
| `validate_tasks.py` | Anti-cheat gate for tasks: doing nothing must fail, a bare "done" must fail, the reference must pass. |
| `intake.sh`, `selfcheck.sh` | Check a zip of new tasks; keep only those that pass and are not too close to the sealed set. |
| `overlap.py`, `dedupe.py`, `taskdoc.py` | Leak and near-duplicate checks (word 5-gram Jaccard). |
| `make_sft.py` | Verified runs → training rows: filters (`usable()`), per-task caps, val split, KTO rejects, gate-refusal rewrite. |
| `augment_map.py` | Adds the repo map to existing training rows. |
| `compare.py`, `analyze.py`, `show.py` | Compare two result files; find where a model fails; inspect a run. |
| `fit_judge.py` | Fits the run judge in `select.py`. |
| `checklib.py`, `check_fixtures.py`, `pack_report.py` | Helpers for writing checkers and reporting on task packs. |
| `collect.sh`, `collect_colab.sh`, `run_matrix.sh` | Earlier collection and comparison helpers. |

### `ops/` (GPU sessions)

| File | Role |
|---|---|
| `build_pack.py` | Builds `dist/vary_t_pack.zip` from this repository. |
| `all_in_one.py` | The latest session script (see [OPERATIONS.md](OPERATIONS.md)). |
| `eval_box.py` | Sealed test only, plus the production GGUF. |
| `ten_hours.py` | The 10-hour session that produced final2. |
| `rent_eval.py` | Multi-model sealed test with deadline handling; used by the three above. |
| `make_eval_pack.py`, `make_coll_pack.py`, `merge_adapter.py` | Packs; CPU merge of a LoRA adapter into the base model. |
| `one_session.py`, `rent_round3.py`, `train_round3.py`, `train_1070.py`, `launch_train_1070.py` | Earlier sessions (kept for the record). |

### Other folders

`tests/` (439 tests), `data/` (see [DATA.md](DATA.md)), `prompts/gemini/` (task-writing prompts),
`examples/tasks/` (4 example tasks), `docs/history/` (earlier runbooks and analyses, kept unchanged).

---

## 6. How the model is made

```
 tasks (Gemini writes task + checker + reference)  -> tools/validate_tasks.py, overlap.py  -> 8,465 training tasks
        |
        v
 collection: our model (and, once, a Qwen3.6-35B-A3B teacher) works each task in the harness on a rented GPU;
             every run is recorded with verified = the task's checker result
        |
        v
 tools/make_sft.py: keep verified runs whose report is backed by the log; strip collection hints;
                    cap per task and per scenario; hold out 5 % of tasks; collect our own failed runs for KTO
        |
        v
 train/train_sft.py: LoRA SFT (bf16, r=16, lr 2e-4 from scratch or 5e-5 warm, max length 4,096)
                     then KTO (lr 5e-6, beta 0.1) on our own failed runs vs passed runs
        |
        v
 ops/merge_adapter.py + llama.cpp convert + quantize -> Q4_K_M GGUF -> sealed test (ops/rent_eval.py)
        |
        v
 ship only if the sealed test is not worse than the current model
```

Settings that matter, learned the hard way:
- **bf16 LoRA, not 4-bit QLoRA** for Qwen3.5 (Unsloth's advice; it also measured better here).
- **Max length 4,096.** At 3,072 the longest (hardest) runs were dropped.
- **Long runs are dropped** from SFT (`--max-turns 13`) except long incidents and recovery, which are long by nature.
- **Recovery runs are doubled** in the training mix; dropping them caused a measured regression in session 1.
- **KTO stays small and guarded.** It stops itself when passed runs start losing probability; in session 2 it stopped
  at step 81 of a planned longer run and still added +3.5 points.

---

## 7. History and measured results

| When | What | Sealed result (721 tasks) |
|---|---|---|
| Rounds 1-2 | Tools, policy, harness; collection with the base model; round-2 LoRA | r2: 64.2 % (base 62.8 %) |
| Session 1 (RTX 3090) | SFT on 2,235 verified runs + KTO on 689 failed runs | final1: 68.4 %; with helpers 68.8 % |
| Tool polish | 124-tool toolbox, retrieval, memory, judge for multi-try | (measured inside session 2) |
| Session 2 (RTX 3090, 10 h) | Teacher solved 477 of 1,140 never-solved tasks; own model 6,160 tasks; 4,907 training rows; training slow on old PyTorch → automatic warm start from final1 | final2: 69.5 %; **with helpers 71.8 %** |
| Analysis | 115 of 203 failures were false "done"; long incidents limited by steps | → prove-it gate, stretching budget |
| Handoff | Prove-it gate, self-verification training, all-in-one script, this repository | see section 9 |
| Session 3 (RTX 3090, 1.4 h) | All-in-one run: gate measured, training skipped (collection window, kernel and ordering bugs, fixed) | final2 + gate: 70.9 % (no detectable change) |

Full numbers and error bars: [RESULTS.md](RESULTS.md).

---

## Artifacts outside git

These files exist but are not in the repository (too large, or made after this snapshot). The maintainer keeps them;
they should be uploaded as **Release** files of this repository (or to Hugging Face).

| File | What | Where it was at handoff |
|---|---|---|
| `adapter_final2.zip` | **The current best adapter** (final2; 71.8 % with helpers) | maintainer's PC, `Downloads\run2\` |
| `adapter_sft2.zip` | final2 before KTO (66.0 %) | same |
| `adapter_final.zip` | final1 (68.4 %) | maintainer's PC |
| `adapter_round2.zip` | round 2 (64.2 %), 124,215,054 bytes | maintainer's PC |
| `collected_traj.zip` | session-2 runs: 1,140 teacher + about 6,000 own-model runs | `Downloads\run2\` |
| `sft_data.zip` | session-2 training data (4,907 train rows, 273 val, 1,300 KTO rejects) | `Downloads\run2\` |
| `eval_results.zip` | the sealed results (also in `data/results/`) | `Downloads\` |
| `smallagent-4b-Q4_K_M.gguf` | production model file | produced by the all-in-one run (section 9) |

To rebuild any adapter's GGUF: `ops/merge_adapter.py` (CPU) → `llama.cpp/convert_hf_to_gguf.py --outtype bf16` →
`llama-quantize ... Q4_K_M`. `ops/eval_box.py` does all three.

---

## 9. The first all-in-one run (2026-12-21) and what it left open

`ops/all_in_one.py` ran once, on an RTX 3090 (`HOURS=3.5`, finished in 1.4 h, about 13,000 VND of rent). Files:
`data/results/aio_run_2026-12-21/` (summary and full log) and `data/results/sealed_2026-12-18/final2_prove.json`.

**What it measured:** final2 + prove-it gate = **70.9 %** on the 721 sealed tasks, against 71.8 % without the gate.
No detectable difference (see [RESULTS.md](RESULTS.md#the-prove-it-gate-measured-2026-12-21)).

**What it did not do: train.** It collected only 13 runs (8 verified) and correctly refused to train on so little.
Three causes, all found in the log and fixed in `ops/all_in_one.py` afterwards (not yet re-run):

1. *The collection window was 1 minute.* The script reserves time for training and for the sealed test, computed for a
   4.5-hour session. It was started with `HOURS=3.5`. Now the reserve is computed from the real number of tasks, and
   the script stops early with a clear message ("start again with HOURS=x") if the window would be under 25 minutes.
2. *Slow training kernel.* PyTorch came with CUDA 13 while the compiler was CUDA 12.8, so `causal-conv1d` was not
   built and the smoke test ran at 99.7 s/step instead of 6.5. Now a CUDA mismatch triggers the matching PyTorch 2.7.1.
3. *New tasks were never collected.* The collection order only listed tasks with earlier results. Tasks nobody has
   attempted (all the new Gemini tasks) now go first.

**Fresh tests exist (private).** The 721 sealed tasks are public, so they cannot prove anything about a future model.
Two new sealed sets (sx5, sx6: 220 tasks each, 20 per scenario) and 600 training tasks aimed at the weak skills
(hg29 recovery, hg30 partial work, hg31 happy path) were written by Gemini (tasks, checkers and reference solutions
only; see `prompts/gemini/OVERNIGHT5.md`). The sealed sets are **not in this repository** and must never be committed.
Build a pack that uses them with
`python3 ops/build_pack.py --sealed-dir <folder with sx5+sx6 tasks> --pool-add <hg29..hg31 folders> --no-results`.

---

## What comes next

In order of value per hour of work and per unit of GPU money. Expectations are guesses until measured.

1. **Run the all-in-one script again** with the fixes and the new tasks (section 9), on the private sealed sets. `HOURS=4.5` on a 3090; about 20,000-25,000 VND. Training only helps if it has a few hundred new verified runs; check the `collect DONE` line before trusting the rest. Also worth one cheap run: the same final2_full twice (A/A) to put a number on run-to-run noise.
2. **Teacher corrections on the student's own failures.** Instead of the teacher solving tasks from scratch, let it
   take over a failed run of our model at the first wrong step and finish it; keep only verified results. Published
   work (SCoRe, DAgger-style agent training) shows this beats plain imitation for small students, and it targets
   recovery, our weakest skill. Use the Qwen3.6-35B-A3B teacher (Apache-2.0) or any open model with a licence that
   allows training on its output.
3. **Fix happy_path's small regression** (−5 points vs final1_plus): add verified happy-path runs to the next mix and
   check the replay share.
4. **Data clean-up for the next round:** drop runs that finish without a passing check after the last edit; add
   "claimed done while the check failed" to the KTO undesirable set.
5. **Rename the Python package** from `smallagent` to `varyt` (mechanical; update imports, `python3 -m`, the `sa` tool
   and the ops scripts together, and rebuild the packs).
6. **Reinforcement learning with the real tool loop**, with the prove-it result as part of the reward, only after (2)
   and (4) level off; for models of this size, recent work finds data quality and reward design matter more.
7. **Paper:** the claims that hold today are in RESULTS.md (the "real" column). The prove-it gate and the gate-refusal
   rewrite are the natural method contributions; measure both with and without.

---

## 11. Known limits and open problems

- **Recovery after a wrong first try** is below the untrained model (44-46 % vs 59.3 %). The fine-tuned model declares
  victory too early. The gate should help; training on corrections should help more.
- **partial_do_what_you_can** fell from 80 % (final1) to 60-62 % (final2). Unclear yet whether this is noise
  (45 tasks, ±13 points) or the teacher data's style.
- **Best-of-2 does not help** with the current judge. Use the prove-it result to choose between tries instead.
- **The gate covers only tasks with a runnable check.** About half of the false "done" reports had none; the auditor
  and better training must cover the rest.
- **Training speed depends on the GPU driver.** On old drivers PyTorch falls back to 2.7.1 and the model's linear
  attention layers run slowly. Prefer CUDA 13 drivers (see OPERATIONS.md).
- **Multilingual reports**: the model answers in the task's language; the gate's honesty detector knows common
  phrases in 8 languages, not all.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| sealed test | the 721 tasks never trained on; ids `ho_`, `tw_`, `sx1`-`sx4`, `ev_` (new private sets use `sx5`, `sx6`; every `sx` id is refused by training) |
| arm | one model + one flag set in a sealed-test comparison |
| trajectory | one recorded agent run (messages, tool calls, results, verified flag) |
| verified | the task's hidden `check.sh` passed |
| SFT | supervised fine-tuning on verified runs |
| KTO | Kahneman-Tversky Optimization: learns from unpaired good and bad examples; here, our passed vs our failed runs |
| warm start | training starts from an earlier adapter instead of the base model |
| helpers | repo map, memory, pre-check verdict, 18 steps |
| prove-it gate | re-run a real check before accepting "done" |
| step cap | the stretching step budget's upper limit |
| GGUF, Q4_K_M | llama.cpp model file format; 4-bit quantization used for the product |
