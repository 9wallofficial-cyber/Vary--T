# Data

Everything the project trained on or was tested with, where it is, where it came from, and the rules around it.

## Files in this repository

| File | What | Size |
|---|---|---|
| `data/train_pool_tasks.tar.gz` | 8,465 training tasks (folders: `task.md`, `meta.json`, `setup.sh`, `check.sh`, often a reference solution) | 10 MB |
| `data/sealed_eval_tasks.tar.gz` | the 721 sealed test tasks (`tasks/<id>/`), **never train on these** | 0.8 MB |
| `data/trajectories_rounds1-3.tar.gz` | agent runs from rounds 1-3 (`traj_old/*.jsonl`), each marked verified or not by the task's checker | 7 MB |
| `data/results/sealed_2026-12-18/` | sealed-test results of 8 models, one JSON per model, plus `TABLE.txt` | 9 MB |

Not in git (too large, or produced after this snapshot; see [HANDOFF.md](HANDOFF.md#artifacts-outside-git)):
the session-2 trajectories (`collected_traj.zip`: about 7,100 runs, 1,140 of them by the teacher), the session-2
training data (`sft_data.zip`), the model adapters and the GGUF files.

## A task

```
tr_c_0036/
  task.md      what the user asks, in plain words (English, Vietnamese or Indonesian)
  meta.json    id, family, scenario, skill tags, difficulty, environment facts (online? root? tools present?)
  setup.sh     builds the workspace: files, a git repo, a broken service ...
  check.sh     the hidden grader: inspects the final workspace (and for some scenarios the final report)
  solution/    (often) a reference solution, used only to validate that the task is solvable
```

Every task passed `tools/validate_tasks.py` before use: doing nothing must fail, a bare "done" report must fail, and
the reference solution must pass. Tasks that fail any of these are rejected.

## A trajectory

One JSON line per run: the system prompt, the task, every assistant message and tool call, every tool result, and
`"verified": true|false` from the task's checker. `"teacher"` says which model produced it (`local` = our own model).

## Where the data came from

- **Tasks and checkers** were written with the help of Google Gemini, from the prompts in
  [`prompts/gemini/`](../prompts/gemini/), then validated by code. Gemini produced **tasks, checkers and reference
  solutions only**: never agent runs, never reasoning, never training rows.
- **Training runs (trajectories)** were produced by:
  - our own model (Qwen3.5-4B and its fine-tuned versions), in every round;
  - in session 2 only, **Qwen3.6-35B-A3B** (Apache-2.0) as a teacher on 1,140 tasks our model had never solved
    (477 verified, 353 of them used as training rows after filtering).
- **No training text came from Claude or Gemini.**
- Only runs the task's own checker verified were used for supervised training. Failed runs of our own model (never
  the teacher's) were used as "do not do this" examples in KTO.

## Rules that never bend

1. **The sealed test is never trained on.** Ids starting `ho_`, `tw_`, `sx` (so also the newer private sets `sx5`, `sx6`), `ev_` are refused by the training
   scripts; `ops/make_eval_pack.py` accepts nothing else. 5 % of training tasks (an md5 split, see `tools/make_sft.py`)
   are also held out as a development set.
2. **Only checker-verified runs become training examples.** Runs whose final report is not backed by the run log, that
   leaked the collection hint, touched another worker's folder, searched the whole disk, or tried a blocked command are
   dropped (`tools/make_sft.py`, `usable()`).
3. **Same flags for every arm.** A comparison is only valid with identical flags, tasks and harness code.
4. **Only measured numbers are reported.** Guesses are labelled as guesses.

## Licences

- Code: Apache-2.0 (this repository).
- Base model: Qwen3.5-4B, Apache-2.0. Teacher: Qwen3.6-35B-A3B, Apache-2.0.
- Tasks and checkers: written for this project with AI assistance, released here under Apache-2.0.
- Trajectories: produced by Apache-2.0 models running this project's harness, released here under Apache-2.0.
