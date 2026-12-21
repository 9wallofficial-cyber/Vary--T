# Vary-T

**An honest, offline coding and DevOps agent that runs on a small machine.**

Vary-T is a 4-billion-parameter language model (fine-tuned from Qwen3.5-4B) plus the agent around it. It fixes code,
repairs configs and services, works with git and the shell, and it does this **offline, on 4 GB of memory**, through
[llama.cpp](https://github.com/ggml-org/llama.cpp).

What makes it different is not size. It is behaviour:

- **It says what it can and cannot do.** Before any work, plain code (no model) checks the machine and the request and
  answers DO, PARTLY, CANNOT, ASK or CONFIRM.
- **It does not fake "done".** Before a "done" report is accepted, the agent re-runs a real check (the test or verify
  script the task names, or the agent's own last check). If it fails, the report is sent back with the real error.
- **It is safe by construction.** Every tool call passes a safety policy. The agent works in a sandboxed copy of your
  project. You see every change before it is applied, and you can undo it afterwards.
- **It is small and measured.** Every number in this README comes from a 721-task sealed test that the model never
  trained on, with error bars.

> Status: research release, December 2026. The agent code is complete and tested (439 tests). The model is trained
> and measured. Model weights are published separately (see [Model files](#model-files)).

---

## Results (sealed test, 721 tasks, never trained on)

| Model | Pass rate |
|---|---|
| Qwen3.5-4B, no fine-tuning | 62.8 % |
| Vary-T round 2 | 64.2 % |
| Vary-T final1 | 68.4 % |
| Vary-T final2 | 69.5 % |
| **Vary-T final2 + helpers** (repo map, memory, pre-check, 18 steps) | **71.8 %** |

- Final2 + helpers vs the untrained model: **+9.0 points** (95 % range +5.1 to +12.8).
- Final2 + helpers vs final1: **+3.5 points** (+0.1 to +6.8).
- The KTO pass on the model's own failed runs adds **+3.5 points** (+0.8 to +6.2).
- Biggest gains: unclear requests 48.9 % → 73.3 %, long incidents 36.5 % → 74.1 %.
- The prove-it gate (refuses a false "done" until a real check passes) measured **70.9 %** vs 71.8 % without it: no difference we can detect (−1.0, range −3.6 to +1.7). It fires on about 1 % of tasks; it is kept as a safety feature, not a score booster.

The full table, per scenario, and how it was measured: [docs/RESULTS.md](docs/RESULTS.md).

---

## Quick start

You need Python 3.10+ and an OpenAI-compatible model server. Any works: `llama-server` from llama.cpp, Ollama, or a
hosted model.

```bash
git clone https://github.com/9wallofficial-cyber/Vary--T.git
cd Vary--T

# 1. serve the model (see "Model files" for the .gguf)
llama-server -m smallagent-4b-Q4_K_M.gguf --jinja -c 16384 -np 2 --port 8080

# 2. ask before doing: code only, no model needed
python3 -m smallagent verdict "fix add() in calc.py, run the tests, then push to origin"

# 3. let it work: on a COPY of your project; you review the changes, then apply
python3 -m smallagent run "fix add() in calc.py so the tests pass"
python3 -m smallagent history     # what was applied here
python3 -m smallagent undo        # take the last applied change back
```

No GPU, no model? You can still run the whole test suite:

```bash
pip install pytest && python3 -m pytest -q tests     # 439 tests, about 30 seconds
```

---

## How it works

```
 your request
     |
     v
 verdict.py   plain code checks the machine and the request: DO / PARTLY / CANNOT / ASK / CONFIRM
     |
     v
 loop.py      the 4B model works in steps with 6 tools:
              run_shell  read_file  write_file  search_files  run_tests  finish
     |            every call -> policy.py (allow / ask a human / deny) -> sandbox (bubblewrap)
     |            helpers: repo map (retrieval.py), progress memory (memory.py), 124-tool toolbox `sa`
     v
 prove.py     "done"? re-run the real check first; refuse a false done, give a few more steps
     |
     v
 auditor.py   compare the final report with the run log; flag claims the log does not support
     |
     v
 preview.py   show every added / changed / deleted file; apply only if you say yes; undo any time
```

The design rules behind it are in [docs/HANDOFF.md](docs/HANDOFF.md#design-rules).

---

## What is in this repository

| Folder | What it is |
|---|---|
| `smallagent/` | The agent: loop, 6 tools, safety policy, sandbox, preview/undo, verdict, auditor, prove-it gate, retrieval, memory, toolbox. Standard library only. |
| `tests/` | 439 tests: the safety policy (138+ commands), every tool, the loop with scripted models, end-to-end runs. |
| `tools/` | Data tools: validate tasks, build training data, compare results with error bars. |
| `train/` | Training: LoRA SFT with Unsloth, then KTO on the model's own failed runs. |
| `ops/` | One-command GPU sessions for rented machines: collect, train, test, package. |
| `data/` | 8,465 training tasks, 721 sealed test tasks, round 1-3 trajectories, all sealed-test results. |
| `prompts/gemini/` | The prompts used to have Gemini write tasks and checkers (tasks only, never answers). |
| `examples/` | Four small example tasks that show the task format. |
| `docs/` | Everything else. Start with **[docs/HANDOFF.md](docs/HANDOFF.md)**. |

---

## Model files

Model weights are too large for git. They are published as release files:

| File | What | Size |
|---|---|---|
| `smallagent-4b-Q4_K_M.gguf` | The production model for llama.cpp (Q4_K_M) | about 2.7 GB |
| `adapter_final2.zip` | LoRA adapter (r=16, alpha=16) for `unsloth/Qwen3.5-4B` | about 124 MB |

See the **Releases** page of this repository. To rebuild them from scratch, follow
[docs/OPERATIONS.md](docs/OPERATIONS.md).

---

## Documentation

| Document | For |
|---|---|
| [docs/HANDOFF.md](docs/HANDOFF.md) | **A new engineer: read this first.** What exists, why, how it fits together, what is next. |
| [docs/RESULTS.md](docs/RESULTS.md) | Every measured number, with error bars and how it was measured. |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Renting a GPU and running collection, training and the sealed test, step by step. |
| [docs/DATA.md](docs/DATA.md) | The tasks, the trajectories, the data rules and licences. |
| [docs/PROVE_GATE.md](docs/PROVE_GATE.md) | The "prove it before done" check: why and how. |
| [docs/TOOLS.md](docs/TOOLS.md) | The 6 tools, exactly as the model sees them. |
| [docs/TOOLBOX.md](docs/TOOLBOX.md) | The 124-tool `sa` toolbox. |
| [docs/MEMORY_AND_RETRIEVAL.md](docs/MEMORY_AND_RETRIEVAL.md) | Repo map and progress memory. |

---

## Safety

Vary-T is built to be careful, but it is still software that runs commands. Read [SECURITY.md](SECURITY.md).
In short: run it on a copy (the default), keep the sandbox on, never give it credentials it does not need, and never
use `--allow-unsandboxed` on a machine with anything personal on it.

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for the models, tools and data it builds on.

## Citing

If you use Vary-T in research, please cite it with [CITATION.cff](CITATION.cff).
