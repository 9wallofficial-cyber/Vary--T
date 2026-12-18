# Notice

Vary-T is released under the Apache License 2.0 (see `LICENSE`). It builds on the following work.

| Component | Use in Vary-T | Licence |
|---|---|---|
| [Qwen3.5-4B](https://huggingface.co/Qwen) (Alibaba Qwen team), via `unsloth/Qwen3.5-4B` | base model that is fine-tuned | Apache-2.0 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen) (Alibaba Qwen team), GGUF by Unsloth | teacher model for 1,140 runs in session 2 | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | serving, GGUF conversion and quantization (downloaded and built by the GPU scripts, not bundled) | MIT |
| [Unsloth](https://github.com/unslothai/unsloth), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [PyTorch](https://pytorch.org) | training (installed by the GPU scripts, not bundled) | Apache-2.0 / BSD-style |
| [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | optional fast kernels during training (not bundled) | BSD-3-Clause / MIT |
| `smallagent/jsonrepair.py`, `smallagent/redact.py` | vendored from the author's earlier project "OpenSK", unchanged | same author, Apache-2.0 here |

**Tasks and checkers** in `data/` were written for this project with the help of Google Gemini (tasks, checkers and
reference solutions only) and validated by code. **No training text** (agent runs, reasoning) came from Gemini or
Claude. See `docs/DATA.md`.

Methods referenced in the documentation (KTO, agent distillation, SCoRe, DAgger-style training) belong to their authors;
see the papers they come from.
