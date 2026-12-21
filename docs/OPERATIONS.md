# Operations: running collection, training and the sealed test on a rented GPU

This is the runbook. Every GPU session in this project was run on a cheap rented machine (an RTX 3090, an RTX 5060 Ti,
and others) with one script that does the whole job and stops itself in time. This page says which script to use, how
to start it, how to watch it, and what went wrong before and how it is now handled.

---

## 1. Build the pack (on your own computer)

```bash
python3 ops/build_pack.py            # -> dist/vary_t_pack.zip, about 19 MB
```

The pack holds the agent, training and data tools, the GPU scripts, the training tasks, the sealed test (rebuilt
with the agent code of your checkout), earlier trajectories and earlier sealed results.

## 2. Pick the script

| Script | Does | Needs in `/root` | Unzip pack to | Typical time |
|---|---|---|---|---|
| `ops/all_in_one.py` | setup → training smoke test → collect with the production agent (gate on) → self-verification data → short warm training → sealed test of new vs current model → packages the better one | pack, `adapter_final2.zip`, `collected_traj.zip`, `sft_data.zip` | `/work/aio` | `HOURS=4.5` |
| `ops/eval_box.py` | setup → sealed test only (any adapters) → production `.gguf` | pack, `adapter_final2.zip` | `/work/ep` | 1-3 h |
| `ops/ten_hours.py` | the full 10-hour session: optional teacher collection, own collection, data, SFT + KTO, sealed test | pack, the previous adapter as `adapter_final1.zip` | `/work/tp` | `HOURS=9.3` |
| `ops/rent_eval.py` | sealed test of several models ("arms"), used by the three above | see its docstring | | |

Older scripts (`rent_round3.py`, `one_session.py`, `train_1070.py`, ...) are kept for the record; they produced the
earlier rounds.

## 3. Choosing a machine

- **GPU:** 12 GB or more for the sealed test; 16 GB or more for training (bf16 LoRA on a 4B model).
- **CPU:** 8+ cores and 32 GB RAM. Every task runs its own setup, tests and checker on the CPU; with 4-6 cores the CPU
  is the bottleneck. A 4 GB RAM machine cannot merge the model at all.
- **Driver:** prefer CUDA 13 drivers. Newer PyTorch needs them; with an older driver the scripts fall back to
  PyTorch 2.7.1, which works but trains more slowly.
- **Avoid** mining rigs (HiveOS, many 6 GB cards, Celeron CPUs), "Spot" machines for long runs if you can (they can be
  taken back), and anything with low uptime.

## 4. Start a run (example: all in one)

On your computer (Windows `cmd` shown; replace HOST and PORT):

```
scp -P PORT vary_t_pack.zip root@HOST:/root/aio_pack.zip
scp -P PORT adapter_final2.zip collected_traj.zip sft_data.zip root@HOST:/root/
ssh root@HOST -p PORT
```

On the machine:

```bash
apt-get update -y && apt-get install -y python3 python3-venv unzip curl ca-certificates git
rm -rf /work/aio && mkdir -p /work/aio && unzip -oq /root/aio_pack.zip -d /work/aio
cd /root && HOURS=4.5 setsid nohup python3 /work/aio/ops/all_in_one.py > /root/aio.log 2>&1 < /dev/null &
tail -f /root/aio.log
```

`setsid nohup ... &` keeps it running after you disconnect. Ctrl+C only stops `tail`.
Check later with `tail -n 20 /root/aio.log`. At `ALL DONE`, copy `/work/out/*` home, then delete the machine.

Every script is **resumable**: run the same command again and finished stages are skipped (marker files
`/work/.aio_*`, `/work/.th_*`, `/work/.eb_*`). Lower `HOURS` by the time already used.

## 5. Reading the log

| Line | Meaning |
|---|---|
| `start X` / `done X` / `skip X` | a stage started, finished, or was already done |
| `collect: N runs, K verified (P%), R/min` | collection progress, every 10 minutes |
| `SFT speed: S s/step; F steps fit ...` | training measured itself; if too slow it restarts warm from the previous adapter |
| `WARM START from ...: 496 LoRA tensors loaded` | training continues from the previous model (good) |
| `kto step a/b ... margin` | KTO progress; it stops itself if passed runs start losing probability |
| `arm X: n/721 done, k passed (p%)` | sealed test progress |
| `STAGE FAILED: ...` | it stopped; the last 25 lines of that stage's log follow |

## 6. What went wrong before, and what handles it now

| Problem seen | Cause | Now handled by |
|---|---|---|
| Newest PyTorch "cannot use this GPU" | driver older than the PyTorch build (CUDA 12.9 driver vs cu130 wheels) | fallback to PyTorch 2.7.1 for CUDA 12.6 / 12.8 |
| Training 46 s/step instead of ~4 | without the `causal-conv1d` / `flash-linear-attention` kernels the model's linear-attention layers run in slow reference code | `causal-conv1d` is built against the installed PyTorch; `fla` only on PyTorch ≥ 2.11; a smoke test measures the speed |
| `flash-linear-attention` 0.6 import error | needs PyTorch ≥ 2.11; also pulls `torchao`, which breaks on old PyTorch | not installed on old PyTorch; smoke test retries without it |
| Training too slow to finish in time | old PyTorch | `/work/STOP_AT` wall-clock limits; warm restart from the previous adapter; KTO skipped if no time |
| Orchestrator crashed reading the training log | the progress bar wrote a partial UTF-8 character | every log read uses `errors="replace"` |
| `nvcc fatal: Unsupported gpu architecture 'compute_120'` | RTX 50xx needs CUDA ≥ 12.8 to compile | the scripts install the CUDA 12.8 compiler when the card needs it |
| "CUDA driver initialization failed" once | host-side glitch on a shared machine | it came back by itself; if it repeats, change machine |
| Job died when the SSH window closed | started without `setsid` | always `setsid nohup ... < /dev/null &` |
| Copy to the PC failed | file not downloaded first, or wrong folder | `dir` before `scp`; scripts print exact paths |
| Collection ran 1 minute, training skipped (2026-12-21) | `HOURS=3.5` while the reserves were computed for 4.5 h | reserves now come from the real number of sealed tasks; the script stops with "start again with HOURS=x" if under 25 min remain |
| Smoke test 99.7 s/step on a 3090 | PyTorch for CUDA 13 next to a CUDA 12.8 compiler: `causal-conv1d` cannot be built | a CUDA mismatch now installs the matching PyTorch 2.7.1 first |
| New tasks never collected | the collection order only used tasks that had earlier results | tasks never attempted go first |
| `python3: No such file` / `unzip: command not found` on a bare machine | minimal Ubuntu image | `apt-get update -y && apt-get install -y python3 python3-venv unzip curl ca-certificates git` before anything else |

## 7. Costs seen (Vietnamese rental market, December 2026)

| Machine | Price | Used for |
|---|---|---|
| RTX 3090 24 GB, 28-56 cores | about 6,500 VND/h | the 10-hour session (teacher + collection + training) |
| RTX 3090 24 GB, 12 threads | about 5,800 VND/h | the all-in-one run of 2026-12-21 (1.4 h, sealed test at 13 tasks/min) |
| GB10 (ARM), V100, T4, P100 | 3,300-14,000 VND/h | **not used**: ARM breaks the x86 setup, older cards have no bf16 |
| RTX 5060 Ti 16 GB, 6 cores | about 3,700 VND/h | sealed tests, the all-in-one run |
| RTX A4000 16 GB | about 3,200 VND/h | (considered; low uptime) |

A full sealed test of one model takes 40-60 minutes on these cards.

## 8. Safety on rented machines

- The harness runs the agent with `--allow-unsandboxed` **only** because these are throw-away machines with nothing
  personal on them. Never do that on your own computer.
- Do not log in to personal accounts on a rented machine, do not copy API keys to it, and type SSH passwords yourself.
- Delete the machine when the results are home. Many providers auto-renew.
