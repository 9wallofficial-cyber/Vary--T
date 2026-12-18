# Contributing

Thank you for helping. A few rules keep the results trustworthy.

## Before you open a pull request

```bash
python3 -m pytest -q tests      # all 439 tests must pass (the agent itself needs only the standard library)
```

- **New behaviour needs a test.** Look at `tests/test_prove.py` for the style: a scripted model plays fixed tool calls
  against a real tool runner.
- **The six tools do not change.** Names, arguments and normal output formats are what the model was trained on. Add
  aliases in `tools.canonical_call` instead; add capabilities to the `sa` toolbox instead of new tools.
- **Defaults change only with a measurement.** A change that alters what the agent does by default needs a sealed-test
  comparison against the current default (same tasks, same flags otherwise). Put the numbers in the PR.
- **Never add sealed tasks to training data.** Ids starting `ho_`, `tw_`, `sx1`..`sx4`, `ev_` are test-only.
- **No training text from closed models** whose terms forbid it. Tasks and checkers written with AI help are fine;
  agent runs must come from models whose licence allows training on their output.

## Adding tasks

Each task is a folder with `task.md`, `meta.json`, `setup.sh`, `check.sh` and ideally `solution/`. Run
`python3 tools/validate_tasks.py <folder>` (doing nothing must fail, a bare "done" must fail, the reference must pass)
and `python3 tools/overlap.py` to make sure it is not a near copy of a sealed task. The prompts in `prompts/gemini/`
show the format and the checks expected.

## Style

Plain Python 3.10+, standard library in `smallagent/`, short functions, comments that say *why*. Docs in plain English.
