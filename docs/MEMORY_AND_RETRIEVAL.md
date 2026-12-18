# Memory, retrieval and the model client

Four light pieces around the model. No embeddings, no vector database, no extra packages, no network: a 4B model on a
4 GB machine cannot afford them, and the measurements below show where the real losses are.

## What the data said first (round 2 eval, 362 sealed runs; round 3 collection, 1,805 runs)

- **Context was not the problem.** Compaction never triggered in 362 runs: prompts were about 1,200 tokens per step
  (median), 1,700 at the 90th percentile, against a 6,000 budget. Memory compaction alone would change nothing there.
- **Steps were the problem.** 2,505 shell calls were `ls`/`find` exploring; runs that took 12+ steps passed about half
  as often as short ones (49 % at 12-13 steps, 25 % at 14, against 85 % at 6-8).
- **Long outputs hid the reason.** Tool output is cut to about 2,400 characters (top and bottom kept); a failing test's
  assertion line is often in the cut middle.

So the work went to: find the right files without exploring, keep the failure reason visible, keep the facts when a
long run is shortened, and make the model server connection sturdy.

## 1. Repo map: light retrieval (`smallagent/retrieval.py`)

At the start, a short block in the ENVIRONMENT tells the model where to look:
```
REPO MAP (33 text files; most relevant to the task first, by keyword match; verify by reading):
- logs/incident.log:1-4 (named in the task)
- tests/test_mk_tgt.py:4-8 class T (matches: target, unittest)
- src/mk_tgt.py:1-12 (used by tests/test_mk_tgt.py)
- config/mkt.json:1-5 (used by src/mk_tgt.py)
```
How: BM25 over code-aware words (snake_case and camelCase split, path words weighted), chunks = Python functions and
classes with exact line ranges (ast), 30-line windows for other files; files the task names get top rank, and their
content widens the query (an incident log's error words); then links are followed: a test → the module it imports →
the config file that module opens. The index is cached in `.sa/index.json` and only changed files are re-read.

**Measured** (does the map list the file(s) the model actually edited in a passed run?):

| Set | Tasks with a map | Listed | In the top 3 lines |
|---|---|---|---|
| round-3 training tasks, 300 passed runs (I looked at misses here, so this is optimistic) | 263 | 98 % | 65 % |
| sealed test tasks (never looked at) | 16 | 100 % | 44 % |

On the sealed tests most projects have 3 files or fewer (98 of 114), and the map stays silent there on purpose: it
matters for bigger projects and real repositories, not for this test set. Size about 540 characters (about 160 tokens);
build time about 1 ms on these projects. **Not yet measured: whether the model passes more tasks with it.**
Turn on with `--repo-map` (harness); on by default in `python3 -m smallagent run`. Mid-run: `sa map QUERY`, `sa related QUERY`.

## 2. Key error lines that survive the cut (`smallagent/errfocus.py`)

When a failing command's output is longer than the limit, the lines that say why are added after the cut output:
```
key lines from the cut output:
  FAIL tests.test_m.T.test_b at tests/test_m.py:9: AssertionError: 3 != 4
```
Understands unittest, pytest, Python tracebacks (the deepest frame in the project, not in libraries), node, compilers
(`file:line:col: error`), shell (`line N:`). Only on failures that were cut; short outputs are unchanged. Always on.

## 3. Progress ledger and compaction (`smallagent/memory.py`)

The ledger is kept from the log, no model involved: files changed (also by `sa` tools), the test results (last first),
failed commands with their reason, blocked actions, files read. It is shown
- with the step-budget warning (3 steps before the limit), so the final report can say exactly what is done and not done;
- after a compaction, as one NOTES message, so facts from shortened outputs are not lost.

Compaction (when the conversation is over budget): older outputs become summaries that keep the exit code, the
`result:` line and the key error lines; an older read of a file read again later becomes "superseded"; older
`write_file` calls keep their path. It shrinks to 60 % of the budget so it happens rarely, which keeps the server's
prompt cache useful. If the server still says the prompt is too long, the loop shortens harder once and retries.
Ledger: `--memory` (harness); on by default in `smallagent run`. The new compaction is always on (the old one never fired).

## 4. Model client (`smallagent/llm.py`)

- "Prompt too long" (HTTP 400/413 with context words) is its own error, so the loop can shorten and retry instead of
  retrying blindly.
- "Loading model" / busy / overloaded (HTTP 429, 5xx): waits and retries for up to about 90 seconds.
- Other refusals (bad key, bad request) fail at once with the server's message.
- Local servers (127.0.0.1 / localhost) get `cache_prompt: true`: llama-server reuses the cached prompt prefix, so each
  step only processes the new messages.

## How to know if this helps (the next GPU job)

Run the sealed test with the same model three times, identical otherwise: plain; `--repo-map --memory`;
`--repo-map --memory --toolbox-hint`. Compare the pooled weak-scenario pass rate and the median steps per run with
`tools/compare.py`. Keep a switch on by default only if it helps.
