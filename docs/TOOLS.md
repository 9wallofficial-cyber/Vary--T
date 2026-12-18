# The agent's tools: exact contract

The agent has exactly six tools: `run_shell`, `read_file`, `write_file`, `search_files`, `run_tests`, `finish`.
Their names, arguments, descriptions and **normal output** are identical to the training data. Only edge cases and
errors behave better. Code: `smallagent/tools.py`. Tests: `tests/test_tools.py`, `tests/test_tools_loop.py`,
`tests/test_tools_fuzz.py` (run `python3 -m pytest -q tests`).

## Plus the toolbox: `sa`, about 120 more tools at zero prompt cost

The six tools above are all the model sees in its tool list. Behind `run_shell` there is one more command, `sa`, with
124 small exact tools (edit with backup and undo, json/yaml/toml/ini/.env/csv/xml/sqlite, git, cron, systemd, compose,
Dockerfile, logs, secrets, permissions, risky-script reading, dates, semver, exact maths, and `sa map` / `sa related` retrieval). Full reference, generated from
the code: `docs/TOOLBOX.md`. Why not 122 tool schemas: each costs about 70 prompt tokens on every step, and the model was
trained on 4,096-token conversations; `sa` costs nothing until used, and `sa help` fits in one tool result.
`sa` is on the agent's PATH (also inside the bwrap sandbox), the safety policy judges every file an `sa` tool writes like
`write_file` (and `sa rm` / `sa move` like `rm` / `mv`), and the harness removes `.sa/` (backups, trash) before a task's check.

## Guarantees

1. **A tool never raises.** Every problem comes back as text that starts with `ERROR:` (or `exit_code: N` for commands)
   and says what to do next. 1,500 random malformed calls are tested (`test_tools_fuzz.py`).
2. **Nothing outside the workspace.** Every path goes through one check: `..`, absolute paths, symlinks out, `~`,
   `$HOME`, `file://` are resolved first and refused if they land outside. The agent sees the workspace as `/workspace`.
3. **Nothing waits for a human.** stdin is empty, pagers and editors are `cat`/`true`, git and ssh never prompt,
   apt and pip are non-interactive, colours are off.
4. **Nothing hangs.** Every command has a time limit (default 20 s, tests 60 s). A command that leaves a background
   process (a server, `sleep 100 &`) returns at once; the background process is killed when the run ends.
5. **No half-written files.** `write_file` writes a temp file and renames it. A file keeps its line endings (CRLF),
   encoding (latin-1, BOM) and permissions (an executable script stays executable).
6. **No false test passes.** `run_tests` ends with one plain `result:` line. "0 tests ran" is reported as
   `result: NO TESTS RAN (nothing was tested; this is not a pass)`, never as a pass.
7. **The safety policy sees every call in its final form.** Repairs happen before the policy check, so an alias
   (`bash`, `execute`) or an edit cannot slip past it (`test_alias_does_not_bypass_policy`).

## Call repair (before anything runs)

Small models get the call format wrong. `canonical_call()` fixes it, the transcript records the **fixed** call (so
training data stays clean), and `metrics.repaired_calls` counts how often it happened.

| What the model sent | What runs |
|---|---|
| tool name `bash`, `shell`, `execute`, `run_command`, `terminal`, ... | `run_shell` |
| `cat`, `open_file`, `view_file`, `read` | `read_file` |
| `create_file`, `save_file`, `write` | `write_file` |
| `grep`, `search`, `find_in_files` | `search_files` |
| `pytest`, `test`, `run_test` | `run_tests` |
| `final_answer`, `done`, `submit`, `attempt_completion` | `finish` |
| `functions.run_shell`, `Run-Shell` | `run_shell` |
| argument `cmd`, `script` / `file_path`, `filename` / `text`, `data` / `query`, `regex` / `summary`, `answer` ... | the right argument |
| `{"arguments": {...}}` or `{"arguments": "{...json...}"}` | unwrapped |
| a bare string (`"ls -la"`) | the tool's main argument |
| `command: ["ls", "-la", "my dir"]` | `ls -la 'my dir'` |
| `command: ["cd src", "make"]` | two command lines |
| `content: {"a": 1}` (an object) | pretty JSON text |
| `search_files` / `run_tests` without `path` | path `.` |
| `str_replace` / `edit_file` with path, old_str, new_str | read the file, replace exactly once, then a normal `write_file` with the full new content |
| `str_replace_editor` with command `view` / `create` / `str_replace` | `read_file` / `write_file` / the edit above |

Edits: the old text must appear exactly once (else `ERROR: ... appears 3 times ... include more surrounding lines`,
nothing changed). Not found: `ERROR: old_str was not found ... The closest line in the file is: '...'`.
A second chance ignores trailing spaces. `replace_all: true` replaces every copy.

Cannot be repaired → one clear error, nothing runs:
`ERROR: unknown tool 'x'. Available tools: ...` · `ERROR: invalid arguments for write_file. Required: path, content, as a JSON object. Missing: content (you sent: path).` ·
`ERROR: run_shell needs a non-empty command.` · `ERROR: finish needs a message: ...`

## run_shell(command)

Normal output (unchanged): `exit_code: N` then `stdout:` and/or `stderr:` blocks, or `(no output)`.

| Case | Result |
|---|---|
| Timeout | `exit_code: 124`, the output produced **before** the stop, and a hint to background servers |
| Killed by a signal | `exit_code: 128+signal` (137 for kill -9) |
| Command not found | `exit_code: 127` |
| Colour codes, progress bars (`\r`) | removed; only the final state of each line is kept |
| Huge output | top 65 % and bottom of the text, with `[N chars truncated]` in between (default limit 2,400 chars); if the command failed, the lines that say why are added after the cut (`key lines from the cut output:`) |
| `/workspace/...` in the command | rewritten to the real folder |
| Prompts (`read`, git editor, ssh password) | get empty input / `true` and continue |

## read_file(path)

Normal output (unchanged): the file's text. Windows line endings are shown as normal lines.

| Case | Result |
|---|---|
| Not found | `ERROR: File not found: app.py Did you mean: src/app.py?` |
| A folder | `ERROR: Path is a directory: src. It contains: a.py, b/, ... Read one of the files.` |
| Binary (NUL bytes, mostly control bytes) | `ERROR: x.bin is a binary file (N bytes) ... file x.bin; xxd x.bin \| head` |
| Empty | `(empty file)` |
| UTF-8 BOM, latin-1, UTF-16 | decoded correctly |
| Longer than the limit | whole lines from the top and bottom, and the exact command for the rest: `... [lines 41-180 of 220 not shown. To read them: run_shell sed -n '41,100p' big.txt ...] ...` |

## write_file(path, content)

Normal output (unchanged): `Wrote N bytes to path` (N = characters).

| Case | Result |
|---|---|
| Missing parent folders | created |
| Existing CRLF file | written back with CRLF |
| Existing latin-1 / BOM file | written back in the same encoding (UTF-8 if a character does not fit) |
| Existing executable | stays executable |
| New file starting with `#!` | made executable |
| Content with no line breaks but several literal `\n` (double-escaped JSON) | written as real lines, and the result says so (not for .json) |
| Path is a folder / goes through a file | `ERROR` with what to do |

## search_files(pattern, path)

Normal output (unchanged): `file:line: text`, up to 40 lines, then `... [N more matches not shown; use a narrower pattern or path]`.

| Case | Result |
|---|---|
| Invalid regex (`add(a`) | searched as plain text |
| Regex finds nothing but the plain text does (`$5.00 (net)`) | plain-text matches, with a note |
| Nothing with this case | case-insensitive matches, with a note |
| Nothing at all, but file **names** match | `No matches ... File names that contain it: ...` |
| Skipped | `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, caches, binary files, files over 1 MB, symlinks out |
| Match far into a long line | the snippet is centred on the match |

## run_tests(path)

Normal output: the test command's output as before, **plus one last line** `result: PASS (...)` /
`result: FAIL (exit N) (...)` / `result: NO TESTS RAN ...` / `result: TIMED OUT ...` / `result: COULD NOT RUN ...`.

What it runs (first that fits):

| Path | Command |
|---|---|
| `.py` file using `unittest.TestCase` | `python3 -m unittest -v file` (same as the training data) |
| `.py` file with plain `test_` functions | pytest if installed, else the built-in runner (runs test functions, `Test*` classes and TestCase classes; skips tests that need pytest fixtures and says so) |
| folder with Python tests | pytest if installed; else `unittest -v <every test file>` when all are TestCase files, else the built-in runner. Finds `test*.py` **and** `*_test.py`, also in folders without `__init__.py` |
| `package.json` with a real `test` script | `npm test --silent` |
| `*.test.js` / `test*.js` | `node file` for each |
| `go.mod` / `Cargo.toml` | `go test ./...` / `cargo test --offline -q` |
| `Makefile` with a `test:` target | `make -s test` |
| `.bats` / `test*.sh` | `bats` / `bash file` |
| a folder with none of these (e.g. `src/`) | the project root is tried, then `exit_code: 5 ... No tests found ...` and `result: NO TESTS FOUND` |

`PYTHONPATH` contains the project root (and `src/` if present), so `from calc.m import inc` works from any test folder.
If unittest says "Ran 0 tests" (pytest-style files), the run is repeated with pytest or the built-in runner.

## finish(message)

Unchanged: returns `{"status": "finished"}` and stores the message. An empty message is refused.

## Changing this file safely

- Never change `tool_schemas()` text or the normal output formats without retraining: the model learned them.
- Every new edge case gets a test in `tests/test_tools.py` first.
- `python3 -m pytest -q tests` must stay green (215 tests at the time of writing).
