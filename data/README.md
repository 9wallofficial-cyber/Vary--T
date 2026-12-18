# data

| File | What |
|---|---|
| `train_pool_tasks.tar.gz` | 8,465 training tasks |
| `sealed_eval_tasks.tar.gz` | 721 sealed test tasks: **never train on these** |
| `trajectories_rounds1-3.tar.gz` | recorded agent runs, rounds 1-3 |
| `results/sealed_2026-12-18/` | sealed-test results of 8 models |

Unpack with `tar xzf <file>`. What each one contains, where it came from, the rules and the licences:
[`docs/DATA.md`](../docs/DATA.md). `python3 ops/build_pack.py` packs them for the GPU scripts.
