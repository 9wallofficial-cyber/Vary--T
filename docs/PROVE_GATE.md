# The prove-it gate

Code: [`smallagent/prove.py`](../smallagent/prove.py), wired into [`smallagent/loop.py`](../smallagent/loop.py).
Tests: [`tests/test_prove.py`](../tests/test_prove.py). On by default in `python3 -m smallagent run`
(turn it off with `--no-prove`); in the harness, `--prove`.

## Why

The most common way a small agent fails is not a wrong edit. It is a **wrong report**: "done, tests pass" when they do
not. In our sealed test, 115 of final2_full's 203 failures were exactly that. Published studies of coding agents find
the same thing (fabricated success in about a quarter of failed runs), and they find that a model reading the final
report cannot reliably spot it, while a deterministic check of the real state catches several times more.

So the agent is not allowed to grade its own homework with words. It has to show the check passing.

## What it does

When the agent calls `finish` with a report that claims success:

1. **Pick a check.** First a check the task itself names in backticks (`tests/test_x.py`, `db/verify_x.py`,
   `scripts/check.sh`, `pytest ...`, `npm test`, `go test ...`). If there is none, the last check-shaped command the
   agent ran itself (pytest, unittest, npm/go/cargo/make test, bats, verify/check scripts, `nginx -t`, ...).
2. **Run it**, through the same safety policy, sandbox and timeout as any tool call.
3. **Read the result** deterministically: the `result: PASS|FAIL` line of `run_tests`, or the exit code of the command.
4. If it **fails**, the report is not sent. The agent sees the real output, is told to fix the cause or report honestly,
   and gets 3 more steps. This happens at most twice per task.
5. If it **passes**, or no check exists, or the output says nothing usable (command not found, timeout), the report is
   accepted as it is.

## What it never does

- It never runs the hidden grader (`check.sh`). It only uses what the task text shows or what the agent already ran.
- It never runs anything that changes state: commands containing `rm`, `mv`, `cp`, `chmod`, `tee`, `sed -i`, redirects,
  `git push/reset/checkout/commit`, installs, downloads, `kill`, `systemctl`, `docker run` and similar are refused as
  checks, and the safety policy must allow the command outright (not "ask a human").
- It never blocks an honest report. A report that says NOT DONE, PARTIAL, BLOCKED, CANNOT, asks a question, refuses,
  or says there was nothing to fix is accepted immediately, in English, Vietnamese, Indonesian, Chinese, German,
  French, Spanish and Portuguese.

## Measured

On the 721-task sealed test the gate changed the overall pass rate from 71.8 % to 70.9 % (paired range −3.6 to +1.7):
no detectable effect. It checked 164 reports of success and refused 15, on 9 tasks (7 of them passed, the same 7
passed without the gate). So it is a rare safeguard, not a score booster. Details and the per-scenario table:
[RESULTS.md](RESULTS.md#the-prove-it-gate-measured-2026-12-21). The self-verification training rows built from its
refusals (`make_sft.rewrite_gate`) were **not** trained on yet: the all-in-one run collected only 13 runs (see
HANDOFF.md section 9), so whether the gate helps through training is still open.

## The stretching step budget

Also in `loop.py` (`step_cap`; CLI default 22, harness `--step-cap 22`). When the step limit is near and the agent
changed files in its last 4 steps, it gets 4 more steps instead of the "budget almost used" warning, up to the cap.
An agent that is only looking around does not get more steps. This targets long incidents, which were failing at the
step limit (36.5 % → 74.1 % when given 18 steps).

## Training from the gate

When the gate refuses a false "done" during data collection, [`tools/make_sft.py`](../tools/make_sft.py)
(`rewrite_gate`) turns that run into a self-verification lesson: the refused `finish` call is replaced by the check
itself and its real output. The model learns to run the check before finishing, and never sees the false claim as
something to imitate. [`ops/all_in_one.py`](../ops/all_in_one.py) uses this.

## How it is measured

The release rule is simple: the gate ships on by default only if the sealed test with the gate is not worse than
without it, on the same 721 tasks. See [RESULTS.md](RESULTS.md) for the latest numbers and
[OPERATIONS.md](OPERATIONS.md) for how to run the measurement.
