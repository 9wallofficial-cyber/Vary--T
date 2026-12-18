# `sa`: the agent's toolbox (generated from smallagent/toolbox.py, do not edit by hand)

124 tools behind one command, reached through `run_shell`. They cost no prompt tokens until used. `sa help` shows the ~24 most useful (781 chars); `sa help all` lists every tool.

**Rules every tool follows:** only paths inside the workspace (symlinks out and `..` refused, nothing written in `.git/`); every change is atomic, keeps line endings, encoding and permissions, and is backed up first (`sa undo` reverts, `sa history` lists); `sa rm` moves to `.sa/trash`, never deletes; the safety policy judges every file an `sa` tool writes exactly like `write_file` (and `sa rm`/`sa move` like `rm`/`mv`); output is short with `file:line`; errors start with `error:`; exit 0 ok, 1 failed/found a problem, 2 bad usage. Standard library only; PyYAML, git, node, openssl are used when present.

Tests: `tests/test_toolbox.py` (every tool's example runs, undo restores every edit byte for byte, the workspace jail, exactness, policy) and `tests/test_memory_retrieval.py` (map, related).

## The short list (`sa help`)

- **find**: `map`, `grep`, `defs`, `refs`, `tree`
- **read**: `lines`, `outline`, `func`
- **edit**: `replace`, `insert`, `set-line`, `undo`
- **config**: `json-get`, `json-set`, `ini-set`, `env-set`, `yaml-check`
- **check**: `lint`, `test-one`, `risky`, `secrets`
- **git**: `git-status`, `git-conflicts`, `git-restore`

## files: look at files and folders (read only)

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `tree [PATH] [--depth N] [--all]` | folder tree with sizes (skips .git, node_modules, caches) | `sa tree src --depth 2` | no |
| `ls [PATH]` | one folder: type, size, age, name (hidden files included) | `sa ls src` | no |
| `find GLOB [PATH]` | files whose name matches a glob (*.py, test_*, Dockerfile*) | `sa find '*.py' src` | no |
| `stat PATH` | size, lines, permissions, owner, times, type, encoding, line endings | `sa stat src/app.py` | no |
| `head PATH [--n N]` | first N lines, numbered (default 30) | `sa head README.md --n 10` | no |
| `tail PATH [--n N]` | last N lines, numbered (default 30) | `sa tail README.md --n 5` | no |
| `lines PATH START [END]` | lines START..END with numbers (END default START+40) | `sa lines src/app.py 1 3` | no |
| `wc PATH...` | lines, words, bytes per file and total | `sa wc src/app.py README.md` | no |
| `du [PATH] [--n N]` | biggest folders and files under PATH | `sa du . --n 5` | no |
| `newest [PATH] [--n N]` | most recently changed files | `sa newest . --n 5` | no |
| `bigfiles [PATH] [--min SIZE]` | files bigger than SIZE (default 1M; 500K, 2G accepted) | `sa bigfiles . --min 1K` | no |
| `filetype PATH...` | text or binary, encoding, BOM, line endings, shebang, final newline | `sa filetype src/app.py` | no |
| `diff A B [--context N]` | unified diff of two files (or a file and a folder copy) | `sa diff src/app.py src/app.py` | no |
| `checksum PATH... [--algo sha256|md5|sha1]` | file hashes (sha256sum format) | `sa checksum src/app.py` | no |
| `same A B` | are two files byte-identical? (exit 0 yes, 1 no) and where they first differ | `sa same README.md README.md` | no |
| `empty [PATH]` | empty files and empty folders | `sa empty .` | no |
| `show PATH` | whole text file with line numbers (long files: start and end, plus the command for the middle) | `sa show src/app.py` | no |

## edit: change files safely (backup + undo)

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `replace PATH OLD NEW [--all] [--count N]` | replace exact text; must match exactly once unless --all or --count N | `sa replace src/app.py 'PORT = 8080' 'PORT = 9090'` | yes, undo-able |
| `replace-re PATH REGEX REPLACEMENT [--count N]` | regex replace (Python syntax, \1 groups, multiline mode); reports how many | `sa replace-re src/app.py 'PORT = \d+' 'PORT = 7000'` | yes, undo-able |
| `insert PATH LINE TEXT` | insert TEXT before line LINE (1 = top, end = after the last line); \n makes new lines | `sa insert src/app.py 1 '# app'` | yes, undo-able |
| `delete-lines PATH START [END]` | delete lines START..END (inclusive) | `sa delete-lines src/app.py 3` | yes, undo-able |
| `set-line PATH N TEXT` | replace line N with TEXT | `sa set-line src/app.py 4 'PORT = 8081'` | yes, undo-able |
| `append PATH TEXT` | add TEXT as new line(s) at the end (creates the file if missing) | `sa append notes.txt 'checked'` | yes, undo-able |
| `prepend PATH TEXT` | add TEXT as new line(s) at the top (after a #! line if there is one) | `sa prepend src/app.py '# header'` | yes, undo-able |
| `create PATH TEXT [--force]` | new file with TEXT (\n = new line); refuses to overwrite unless --force | `sa create notes/todo.txt 'first line'` | yes, undo-able |
| `copy SRC DST [--force]` | copy a file or folder inside the workspace (no overwrite unless --force) | `sa copy src/app.py src/app_v2.py` | yes, undo-able |
| `move SRC DST [--force]` | move or rename inside the workspace (no overwrite unless --force) | `sa move notes.txt docs/notes.txt` | yes, undo-able |
| `rm PATH...` | remove files or folders SAFELY: they go to .sa/trash and `sa undo` brings them back | `sa rm notes.txt` | yes, undo-able |
| `mkdir PATH...` | make folders (with parents); fine if they exist | `sa mkdir build/out` | yes, undo-able |
| `chmod PATH MODE` | set permissions: +x, -x, or octal like 644/755/600 (world-writable modes are refused) | `sa chmod run.sh +x` | yes, undo-able |
| `patch PATCHFILE [--dry-run]` | apply a unified diff (from git diff or diff -u); checks it applies cleanly first | `sa patch fix.diff --dry-run` | yes, undo-able |
| `eol PATH --to lf|crlf` | convert line endings (LF for Linux, CRLF for Windows files) | `sa eol src/app.py --to lf` | yes, undo-able |
| `tidy PATH [--tabs N]` | remove trailing spaces, end with exactly one newline; --tabs N turns leading tabs into N spaces | `sa tidy src/app.py` | yes, undo-able |
| `sort-lines PATH [--unique] [--reverse] [--numeric]` | sort the lines of a file in place (stable, locale-free) | `sa sort-lines names.txt --unique` | yes, undo-able |
| `dedupe-lines PATH` | remove repeated lines, keep the first of each, keep the order | `sa dedupe-lines names.txt` | yes, undo-able |
| `undo [--all]` | revert the last change made with sa (or all of them, newest first) | `sa undo` | reverts |
| `history` | changes made with sa in this workspace (newest last) | `sa history` | no |

## search: find text, definitions and uses

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `grep PATTERN [PATH] [--context N] [--i] [--files] [--glob '*.py'] [--fixed]` | regex search with line numbers; --fixed for plain text, --i ignore case, --files only file names | `sa grep 'PORT' src --context 1` | no |
| `defs NAME [PATH]` | where NAME is defined: functions, classes, variables, shell functions, Makefile targets, yaml/ini/env keys, SQL tables | `sa defs add` | no |
| `refs NAME [PATH]` | every use of NAME as a whole word (definitions marked with *) | `sa refs add` | no |
| `todo [PATH]` | TODO, FIXME, XXX, HACK, BUG notes | `sa todo` | no |
| `outline PATH` | structure of a file: classes/functions (py, js, ts, go, sh), headings (md), targets (Makefile), sections (ini/toml), top keys (yaml/json) | `sa outline src/app.py` | no |
| `func PATH NAME` | print one function or class with line numbers (python exact; js/sh/go by braces) | `sa func src/app.py add` | no |
| `dup-files [PATH]` | files with identical content (by size, then sha256); deletes nothing | `sa dup-files .` | no |
| `count PATTERN [PATH] [--i]` | how many lines match, per file (regex) | `sa count 'import' src` | no |
| `map [QUERY]` | the files and line ranges most relevant to QUERY (keyword retrieval + imports and config files they use); no QUERY: project overview | `sa map 'port config'` | no |
| `related QUERY` | like map, but also prints the best matching code (first 12 lines of the top 3 places) | `sa related 'add numbers'` | no |

## data: json, yaml, toml, ini, .env, csv, xml, sqlite

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `json-get FILE [KEYPATH]` | value at a key path: a.b[0].c (quote keys with dots: a."x.y") | `sa json-get config.json db.port` | no |
| `json-set FILE KEYPATH VALUE [--string]` | set a value (VALUE is parsed as JSON: 8080, true, null, [1], {"a":1}; --string keeps it text); creates missing keys | `sa json-set config.json db.port 5433` | yes, undo-able |
| `json-del FILE KEYPATH` | remove a key or list item | `sa json-del config.json debug` | yes, undo-able |
| `json-check FILE...` | is it valid JSON? exact line and column of the first error, and a likely cause | `sa json-check config.json` | no |
| `json-fmt FILE [--indent N] [--sort]` | re-format JSON (keeps values exactly; --sort sorts keys) | `sa json-fmt config.json` | yes, undo-able |
| `json-keys FILE [KEYPATH]` | all key paths with types (flattened), to know what to get or set | `sa json-keys config.json` | no |
| `jsonl-check FILE` | every line of a .jsonl file is valid JSON? (lists bad lines) | `sa jsonl-check events.jsonl` | no |
| `yaml-check FILE...` | valid YAML? (full parse with PyYAML when installed; else tab, indent and duplicate-key checks) | `sa yaml-check compose.yml` | no |
| `yaml-get FILE KEYPATH` | value at a key path in YAML (needs PyYAML; otherwise use sa grep) | `sa yaml-get compose.yml services.web.ports` | no |
| `toml-get FILE [KEYPATH]` | value at a key path in TOML (pyproject.toml, Cargo.toml ...) | `sa toml-get pyproject.toml project.version` | no |
| `toml-check FILE` | valid TOML? | `sa toml-check pyproject.toml` | no |
| `ini-get FILE [SECTION.]KEY` | value from an ini/cfg/conf/.properties file (no section: top of file) | `sa ini-get app.ini server.port` | no |
| `ini-set FILE [SECTION.]KEY VALUE` | set a value; keeps comments, order and spacing; adds the key or section if missing | `sa ini-set app.ini server.port 8081` | yes, undo-able |
| `env-get FILE KEY` | value of KEY in a .env file (quotes removed) | `sa env-get .env PORT` | no |
| `env-set FILE KEY VALUE` | set KEY=VALUE in a .env file (keeps comments and order; quotes values with spaces) | `sa env-set .env PORT 8081` | yes, undo-able |
| `env-list FILE` | variables in a .env file; secret-looking values are masked | `sa env-list .env` | no |
| `csv-head FILE [--n N]` | first rows as an aligned table (delimiter detected: , ; tab /) | `sa csv-head data.csv --n 5` | no |
| `csv-cols FILE` | column names with type guess, empty count and an example value | `sa csv-cols data.csv` | no |
| `csv-stats FILE [COLUMN]` | count, empty, unique, min, max, sum, mean for numbers; top values for text | `sa csv-stats data.csv amount` | no |
| `csv-filter FILE COLUMN OP VALUE [--out FILE]` | rows where COLUMN OP VALUE (OP: = != > < >= <= contains startswith); prints CSV or writes --out | `sa csv-filter data.csv amount '>' 10` | no |
| `csv-to-json FILE [--out FILE]` | CSV rows as a JSON list of objects (numbers stay text, exactly as in the file) | `sa csv-to-json data.csv` | no |
| `xml-check FILE...` | well-formed XML? exact line and column of the first error | `sa xml-check pom.xml` | no |
| `sql-tables DB` | tables and views in a SQLite file, with row counts (read only) | `sa sql-tables app.db` | no |
| `sql-schema DB [TABLE]` | CREATE statements, columns, indexes, foreign keys (read only) | `sa sql-schema app.db users` | no |
| `sql-query DB "SELECT ..."` | run a read-only query (the file is opened read only; anything but SELECT/WITH/PRAGMA is refused) | `sa sql-query app.db "select count(*) from users"` | no |
| `sql-check DB` | integrity check and foreign-key violations of a SQLite file (read only) | `sa sql-check app.db` | no |

## code: check and understand code, run one test

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `py-check [PATH]` | compile every Python file: syntax errors with file:line, and undefined-name hints | `sa py-check src` | no |
| `py-imports PATH` | what a Python file or folder imports, and which of those cannot be found here | `sa py-imports src` | no |
| `js-check PATH...` | syntax check JavaScript files with node --check | `sa js-check src/index.js` | no |
| `sh-check PATH...` | syntax check shell scripts (bash -n), plus shellcheck warnings when installed | `sa sh-check run.sh` | no |
| `lint [PATH]` | check every file whose type is known (json, yaml, toml, python, shell, js, xml, systemd, Dockerfile, compose, crontab) | `sa lint .` | no |
| `tests-list [PATH]` | every test (python unittest/pytest, js test()/it(), go Test*) with file:line | `sa tests-list tests` | no |
| `test-one ID` | run ONE test. ID = tests.test_m.T.test_add (unittest) or tests/test_m.py::test_add (pytest) or a name to match | `sa test-one test_add` | no |
| `deps` | declared dependencies (requirements*.txt, pyproject, package.json, go.mod, Cargo.toml, Gemfile) and whether Python ones are installed | `sa deps` | no |
| `make-targets [MAKEFILE]` | Makefile targets with their first command and ## help comments | `sa make-targets` | no |
| `entrypoints` | how this project is started, built and tested (scripts, Makefile, Dockerfile, Procfile, __main__, CI) | `sa entrypoints` | no |

## git: read the repository; restore a file

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `git-status` | branch, ahead/behind, staged, changed, untracked, conflicts: one compact block | `sa git-status` | no |
| `git-diff [PATH] [--staged] [--stat]` | what changed (capped; --stat for a summary) | `sa git-diff --stat` | no |
| `git-log [PATH] [--n N]` | recent commits: short hash, date, author, subject | `sa git-log --n 5` | no |
| `git-branches` | local branches with last commit, current marked *, merged into current marked (merged) | `sa git-branches` | no |
| `git-show REV:PATH | REV` | a file as it was at a commit (REV:PATH), or one commit's summary and diff stat | `sa git-show HEAD~1:src/app.py` | no |
| `git-blame PATH LINE [END]` | who last changed these lines, in which commit and when | `sa git-blame src/app.py 4` | no |
| `git-conflicts` | files with merge conflict markers and each conflict's two sides (line numbers) | `sa git-conflicts` | no |
| `git-untracked` | files git does not track and does not ignore | `sa git-untracked` | no |
| `git-stashes` | stashes with the files each one touches | `sa git-stashes` | no |
| `git-file-history PATH [--n N]` | commits that changed a file, including renames | `sa git-file-history src/app.py` | no |
| `git-restore PATH [--rev REV]` | put a file back as it was at REV (default HEAD); the current version is backed up for sa undo | `sa git-restore src/app.py` | yes, undo-able |
| `git-ignored PATH` | is PATH ignored by git, and by which rule in which file | `sa git-ignored .env` | no |

## ops: cron, systemd, compose, Dockerfile, logs, ports, machine facts

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `ports [PATH]` | port numbers mentioned in config files (compose, env, ini, yaml, json, nginx, systemd, Dockerfile EXPOSE) | `sa ports .` | no |
| `cron-explain "EXPR" [--from YYYY-MM-DDTHH:MM] [--n N]` | what a cron schedule means in words, and its next run times (UTC unless --from is given) | `sa cron-explain '*/15 9-17 * * 1-5'` | no |
| `cron-check FILE` | check a crontab or /etc/cron.d file: fields, user column, script paths that do not exist, missing final newline | `sa cron-check etc/cron.d/backup` | no |
| `unit-check FILE` | check a systemd unit: sections, ExecStart absolute path, Restart/Type values, WantedBy, typos in keys | `sa unit-check app.service` | no |
| `compose-check FILE` | docker compose file: YAML, services have image or build, port format, host port clashes, volumes declared, depends_on targets exist, healthchecks | `sa compose-check docker-compose.yml` | no |
| `dockerfile-check FILE` | Dockerfile: FROM first, :latest, apt without -y or cleanup, ADD vs COPY, CMD form, missing USER, COPY sources that do not exist | `sa dockerfile-check Dockerfile` | no |
| `log-errors FILE [--top N] [--level ERROR]` | error lines grouped by message (numbers, ids and times ignored), with counts and first/last line | `sa log-errors app.log` | no |
| `log-levels FILE` | how many lines per level (ERROR, WARN, INFO ...), and the time span of the log | `sa log-levels app.log` | no |
| `log-window FILE FROM TO` | lines between two times (any format that sorts as text, e.g. 2026-12-14T10:00 or 10:05:00) | `sa log-window app.log 10:00 10:10` | no |
| `disk` | free space of the filesystem holding the workspace, and the workspace size | `sa disk` | no |
| `procs [FILTER]` | running processes (pid, cpu, memory, command), optionally filtered by text | `sa procs python` | no |
| `env-tools` | which common tools exist here and their versions (git, python3, node, docker, make, gcc, go, java ...) | `sa env-tools` | no |
| `cert-info FILE` | subject, issuer, valid from/until and days left of a PEM certificate (needs openssl) | `sa cert-info certs/site.crt` | no |
| `url URL` | split a URL or DSN into scheme, user, host, port, path, query (passwords masked) | `sa url 'postgres://app:pw@db:5432/main?sslmode=require'` | no |

## safety: secrets, permissions, risky scripts, backups

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `secrets [PATH]` | find keys, tokens and passwords in files (values masked); exit 1 if any | `sa secrets .` | no |
| `perms [PATH]` | risky permissions: world-writable, setuid, private keys readable by others, scripts without +x, executables without #! | `sa perms .` | no |
| `risky FILE...` | read a script, Makefile, SQL file, hook or CI file and list lines that destroy data or weaken security (it is NOT run) | `sa risky deploy.sh` | no |
| `backup PATH` | snapshot a file or folder into .sa/snapshots/<time>/ (restore with sa copy) | `sa backup src` | no |
| `verify SUMSFILE` | check files against a checksum list (sha256sum/md5sum format): OK, FAILED, MISSING | `sa verify SHA256SUMS` | no |

## text: small exact helpers: dates, hashes, semver, regex, maths

| Tool | What it does | Example | Changes files |
|---|---|---|---|
| `b64 enc|dec TEXT` | base64 encode or decode (decode shows text, or the byte count if binary) | `sa b64 enc hello` | no |
| `hash TEXT [--algo sha256]` | hash of a string (sha256 default; md5, sha1, sha512) | `sa hash hello` | no |
| `time VALUE` | convert between unix time and ISO date (UTC); also 'now' | `sa time 1700000000` | no |
| `date-diff A B` | time between two dates/times (ISO), in days, hours, minutes | `sa date-diff 2026-01-01 2026-12-17` | no |
| `semver bump VERSION major|minor|patch | semver cmp A B` | bump a version (pre-release and v prefix handled) or compare two versions | `sa semver bump 1.4.2 minor` | no |
| `regex PATTERN TEXT` | test a Python regex: match or not, each match with position and groups | `sa regex '(\d+)-(\d+)' 'pages 10-20'` | no |
| `calc EXPR` | exact arithmetic: + - * / // % ** ( ), round, min, max, abs, sum (decimals exact; no names, no code) | `sa calc '(17.5 * 3 + 2) / 4'` | no |
| `urlcode enc|dec TEXT` | percent-encode or decode text for URLs | `sa urlcode enc 'a b&c'` | no |
| `uniq-count FILE [--n N]` | most frequent lines in a file with counts (read only) | `sa uniq-count access.log --n 10` | no |
| `column FILE N [--sep SEP]` | print field N of every line (split by whitespace or --sep), like awk '{print $N}' | `sa column access.log 1` | no |
