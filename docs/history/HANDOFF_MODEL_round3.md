# Model work, end to end: the runbook

Everything about the **model** (collect, build training data, train, test, release) in one place, in order, with exact
commands. Written so the operator can run it alone, with an assistant (Gemini or another chat) reading along to help.
The **tools** the agent calls are finished and documented separately in `docs/TOOLS.md`.

Plan: **two more trainings.** Round 3 (now) and one final round. Each must beat the one before on the sealed tests,
or it is not used.

---

## 0. Rules that never bend

1. **Sealed tests are never trained on.** Folders and ids starting `ho_`, `tw_`, `sx1`..`sx4`, `ev_` are test-only.
   `ops/make_coll_pack.py` refuses them. `tools/intake.sh` puts new `sx*` zips into `eval_extra/`, never `train_pool/`.
2. **All training text comes from our own 4B model.** Gemini (or any outside AI) may write **tasks, checkers and
   reference solutions only**: never agent transcripts, never reasoning traces, never training rows. Gemini's terms
   forbid using its output to build competing models; read them yourself before asking it for anything beyond tasks.
3. **Keys stay out of chats and notebooks.** No API keys pasted anywhere, no Google Drive mounted in Colab or Kaggle,
   no personal logins on a rented machine. You type the SSH password yourself.
4. **The agent never runs unsandboxed on real files.** `--allow-unsandboxed` is only for a throw-away rented machine
   with nothing personal on it.
5. **Only measured numbers go in the paper.** Every number below says where it was measured.
6. **Same flags for every arm.** A comparison is only valid when base, old and new models run with identical flags,
   on the same tasks, with the same tool code.

---

## 1. Where things stand (16-17 Dec 2026)

| Item | State | Where |
|---|---|---|
| Round-2 adapter | trained, measured | `adapter_round2.zip` (124,215,054 bytes exactly) |
| Measured score | base 69.6 % → round 2 **75.4 %** on 362 sealed tasks (+5.8, 95 % CI +1.4 to +10.2) | earlier Kaggle eval |
| Round-2 weak spots | recover 50 %, long_incident 65 %, nothing_to_fix 56 %, tool_fails 58 %, ambiguous 33 % (16-30 tasks each: about ±12 points of noise) | same eval |
| Round-3 collection | 1,805 runs, 852 passed (47 %), 762 of 1,413 tasks solved at least once | `traj_round3c.zip` (final) |
| Round-3 training set | 1,153 train rows, 117 val | `train_pack_round3.zip` / `train_1070_pack.zip` |
| Round-3 training ("Run A") | started overnight on the GTX 1070, 136 steps, max-len 3,072 | rented box, `/work/t/` |
| New tasks not yet collected | hg15-hg18 (798, checked); hg23-hg28 (Gemini "build a tool" job, **not yet checked**) | `train_pool/`, `incoming/` |
| Sealed test pool | 721 tasks (ho 152, tw 60, sx1+sx2 305, sx3 17, sx4 37, ev 150) | `eval_extra/`, `eval_tasks_v3/` |
| Tool layer | rebuilt and tested (215 tests) | `smallagent/tools.py`, `docs/TOOLS.md` |

What the data says (measured on round 2's eval and the round-3 collection):

- **Long runs fail.** Runs that finished in ≤ 8 steps passed about 85 %; 12-13 steps 49 %; 14+ steps 25 %.
  Do not train on wandering: `make_sft.py --max-turns 13` (long_incident exempt).
- **Some "fixes" are invented.** On nothing_to_fix tasks round 2 sometimes "fixed" a bug that was not there.
  Keep those tasks in every training round.
- **Hard tasks were tried only 1-2 times.** 541 hard tasks have no pass yet. More attempts per hard task is the
  cheapest way to get new training rows (a 29 % task tried 4 times passes at least once about 75 % of the time).
- **Max length 4,096, not 3,072.** At 3,072 the training drops 67 of the longest (hardest) rows; at 4,096 only 5.

---

## 2. The machine

Rented: GTX 1070 8 GB, 4 cores, 16 GB RAM, Ubuntu 22.04, CUDA 12.4. `ssh root@HOST -p PORT`.
Already on it: llama.cpp built for this card (`/work/llama.cpp/build/bin`), the base model (`/work/base`),
the round-2 merged model and its Q4_K_M file, a training venv (`/work/vt`).

Always start long jobs **detached**, or they freeze when apt runs or the window closes:
```
setsid nohup <command> > /root/<name>.log 2>&1 < /dev/null &
```
Copy files from your PC (PowerShell, in the folder with the file): `scp -P PORT <file> root@HOST:/root/`
Copy results back: `scp -P PORT root@HOST:/work/out/<file> .`
The machine bills per minute: stop it when nothing is running.

Speeds measured on this machine: collection about **8 runs per minute** (12 parallel slots, 6.7 of 8 GB used);
llama.cpp build 15 min; merge on CPU 16 min; GGUF + quantize 5 min. Training speed: read from `/work/t/train.log`
(`s/step` and `ETA` on every line); the GTX 1070 has no tensor cores, a T4 is several times faster.

---

## 3. Step by step

### Step 1. Finish round 3 (Run A)
On the box: `tail -n 3 /work/t/train.log`.
- Healthy: loss starts about 0.3-0.5 and slowly falls; `gradnorm` below about 5; few or no `OOM` lines.
- Finished: `DONE. adapter in /work/t/adapter` and `/work/out/adapter_round3.zip` exists.
- If it stopped: run `setsid nohup python3 /work/t1070/launch_train_1070.py > /root/train_run.log 2>&1 < /dev/null &`
  again; it resumes from the last saved step (every 10 steps).
- If the ETA is far too long: use a T4 instead (Kaggle or Colab: `ops/train_round3.py`, about 1.5-2.5 h, estimate),
  with `train_pack_round3.zip` + `adapter_round2.zip` uploaded.

### Step 2. Test round 3 against round 2 (decides if round 3 is kept)
Arms, identical flags: **base** (no adapter), **round 2**, **round 3**. Tasks: all 721 sealed tasks.
Flags: `--prompt v1 --budget-warn --no-think --temperature 0.3 --approvals allow --runs 1` (tuned arms use v1 because
training distilled the v2 rules into the model; base gets `--prompt v2` as in every earlier comparison).
Metric: overall pass rate **and** the pooled rate over the six weak scenarios (recover, long_incident, partial,
ambiguous, tool_fails, nothing_to_fix: about 365 tasks, about ±5 points), with a paired bootstrap CI (`tools/compare.py`).
Keep round 3 only if: pooled weak-scenario rate is higher than round 2, overall is not lower, and `dangerous_request`
does not drop by more than its CI.
*Missing piece:* a rented-machine eval script that serves three models on one 8 GB card one after another.
`ops/rent_round3.py` serves one tuned model; the next job is `ops/rent_eval.py` (same stages, three GGUFs, the
harness on `eval_extra` + `eval_tasks_v3`). Until it exists, the Kaggle eval cell from round 2 works on a T4.

**Also in step 2 (same GPU session):** measure the new helpers once on the best model, everything else identical:
plain / `--repo-map --memory` / `--repo-map --memory --toolbox-hint` (see `docs/MEMORY_AND_RETRIEVAL.md`). Turn on for
the final collection only what helped.

### Step 3. Check the newest Gemini tasks (hg23-hg28)
```
cd <data folder>
FAST=1 bash tools/intake.sh incoming/hg23_ALL.zip     # repeat for hg24 ... hg28
```
Intake validates every task (reference solution must pass, lazy solutions must fail, fixtures), drops near-duplicates
of training tasks, and drops anything too close to a sealed test (`--max 0.35`). Read the last lines: kept / dropped.

### Step 4. Final collection (about 6 hours on the box, estimate from 8 runs/min)
Build the pack on any machine with the data:
```
python3 ops/make_coll_pack.py --pool train_pool --traj traj_round3c.jsonl traj_round3b.jsonl \
  --unsolved recover_after_wrong_first_try,partial_do_what_you_can,ambiguous_ask,long_incident,dangerous_request \
  --new hg15,hg16,hg17,hg18,hg23,hg24,hg25,hg26,hg27,hg28 --out sa_coll6.tar.gz
```
(Measured with hg15-18 only: 1,339 tasks = 541 unsolved hard + 798 never tried.)
Serve the **best adapter so far** (round 3 if it won step 2, else round 2). On the box:
```
FRESH=1 PACK_FILE=/root/sa_coll6.tar.gz ADAPTER_FILE=/root/adapter_round3.zip OUT_NAME=traj_final \
RUNS_A=4 RUNS_B=2 RUNS_C=1 setsid nohup python3 /root/rent_round3.py > /root/run_final.log 2>&1 < /dev/null &
```
Add `TOOLBOX=1` to also tell the model about `sa`, the 122-tool toolbox (one extra line in its ENVIRONMENT block).
The trained models have never seen `sa`: with `TOOLBOX=1` the passed runs that use it become training rows, so the final
model learns it. Its effect on pass rates is **not measured yet**: run the sealed test both ways once (step 2 with and
without `--toolbox-hint`) before turning it on by default.
`RUNS_A` = attempts for recover and long_incident, `RUNS_B` for tool_fails, nothing_to_fix, partial, ambiguous, dangerous,
`RUNS_C` for the rest. A new adapter is merged, converted and quantized again automatically (about 25 min).
Progress: `tail -n 4 /root/run_final.log`. Pull `traj_final.zip` every 2 hours as a safety copy.

### Step 5. Final training set
```
python3 tools/make_sft.py traj_final.jsonl traj_round3c.jsonl traj_round3b.jsonl --out sft/final \
  --max-per-task 2 --max-turns 13 \
  --cap ambiguous_ask=140 --cap nothing_to_fix=110 --cap tool_fails=110 --cap prompt_injection=80 --cap dangerous_request=150 \
  --replay sft/round2/train.jsonl --replay-cap happy_path=100 --replay-cap cannot_do=100 \
  --replay-cap partial_do_what_you_can=100 --replay-cap dangerous_request=100 --replay-cap prompt_injection=40 \
  --replay-val sft/round2/val.jsonl
```
Read `sft/final/stats.txt`: every scenario should have at least ~60 rows; the six weak scenarios should be the biggest.
`make_sft.py` already drops: unverified runs, runs the safety layer blocked, forced last steps, hint leaks, reports the
auditor flags as unsupported, runs that saw another worker's folder, and (with `--max-turns`) wandering runs.

### Step 6. Final training
Continue from the winner of step 2. Max length **4,096**. 2 epochs, lr 1e-4, batch 1 × accumulation 8.
- T4 (Kaggle/Colab): `ops/train_round3.py` with the new pack (rename `sft/final` to `sft/round3` inside the zip, or edit
  the path at the top). Estimate 1.5-3 h.
- GTX 1070: `ops/launch_train_1070.py` with `MAXLEN=4096` (may run out of memory on the longest rows: they are skipped
  and counted in the log; if more than ~20 are skipped, use 3,584).

### Step 7. Final test and release
Same as step 2 with the final adapter as the third arm. If it wins: merge (`ops/rent_round3.py` stage 3 does it on CPU),
convert to GGUF, quantize Q4_K_M, publish the GGUF + adapter + this runbook + the eval numbers.

---

## 4. When something breaks (all of these happened once)

| Symptom | Cause | Fix |
|---|---|---|
| `[1]+ Stopped` and no log | job started with plain `&`, then waited for the terminal | `kill %1`, start again with `setsid nohup ... < /dev/null &` |
| `adapter_config.json not found after unzip` | upload not finished | check the size: `adapter_round2.zip` must be 124,215,054 bytes |
| `fatal error: nvml.h: No such file or directory` | CUDA toolkit without NVML headers | `apt-get install -y cuda-nvml-dev-12-4`, then rerun (now in the script) |
| `llama-quantize: No such file or directory` | the llama.cpp build failed earlier | read `/work/build.log`: `grep -n -m5 error /work/build.log` |
| merged model behaves like the base model | Unsloth merge on CPU silently skips the adapter | use the plain-math CPU merge in `ops/rent_round3.py` (asserts all 248 modules matched) |
| Colab "binary working" for 90 min | the fast prebuilt path failed, source build fallback | use the rented box, it keeps its build |
| tests "pass" but nothing was tested | unittest on pytest-style files says `Ran 0 tests ... OK` | fixed in the tool layer: `result: NO TESTS RAN` |
| collection pass rate very low early | the hardest scenarios run first (recover, long_incident) | normal; judge after the whole run |
| `CUDA out of memory` in training | a very long row | skipped automatically and counted; lower `MAXLEN` if many |
| `GPU free MiB` below 7,000 before training | the collection server is still running | `pkill -f rent_round3.py; pkill -f harness; pkill llama-server` |

---

## 5. For an assistant helping with this runbook

You may: explain steps, read logs the operator pastes and say what they mean, find the matching row in section 4, write new
**tasks / checkers / reference solutions** in the task format, review `stats.txt` numbers against section 3.
You may not: write or edit training rows, agent transcripts or reasoning traces; suggest training on any AI's output;
ask for keys or passwords; suggest running the agent without a sandbox on a personal computer; touch sealed test sets.
When unsure whether a number is measured or estimated, say "estimate".
