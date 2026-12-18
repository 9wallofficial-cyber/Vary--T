"""The 6 fixed tools. Same names, arguments and normal output format as the training data
(run_shell, read_file, write_file, search_files, run_tests, finish), plus a pluggable runner.

Contract (docs/TOOLS.md has the full table and every edge case):
  * The model sees the SAME output as in training for normal calls. Only edge cases and errors got better.
  * A tool never raises: every problem comes back as text that starts with "ERROR:" (or "exit_code: N" for commands)
    and says what to do next.
  * canonical_call() repairs what small models get wrong before anything runs: tool-name aliases (bash, cat, grep ...),
    argument aliases (file_path, cmd, text ...), wrapped or string arguments, lists and dicts as values, missing optional
    paths, and str_replace-style edits (turned into a full write_file, so the policy and the log see a normal call).

Runners:
  plain  - bash in the workspace directory, scrubbed environment, process-group kill on timeout.
           NOT isolated: the policy layer is the only guard. Fine for eval on a throw-away VM.
  bwrap  - bubblewrap: no network, read-only /usr, writable workspace only. Use this for real runs.
  auto   - bwrap if it works on this machine, else plain.
"""
from __future__ import annotations

import atexit
import difflib
import functools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL_NAMES = ("run_shell", "read_file", "write_file", "search_files", "run_tests", "finish")
REQUIRED = {"run_shell": ["command"], "read_file": ["path"], "write_file": ["path", "content"],
            "search_files": ["pattern", "path"], "run_tests": ["path"], "finish": ["message"]}

# folders that are never worth searching or listing (they are huge, generated, or internal)
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
             ".idea", ".cache", ".gradle", ".next", ".terraform"}
MAX_SCAN_FILES = 20000
PKG_DIR = Path(__file__).resolve().parent
SA_BIN = PKG_DIR / "bin"              # holds `sa`, the toolbox command (about 120 tools, reached through run_shell)
MAX_SEARCH_FILE = 1_000_000
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(\x07|\x1b\\)|\x1b[()][A-Za-z0-9]|\x1b[=>]")


def tool_schemas() -> list[dict]:
    # NOTE: kept word for word as in the training data. Do not "improve" these strings without retraining.
    def fn(name, desc, props, req):
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": {k: {"type": "string", "description": d} for k, d in props.items()},
            "required": req, "additionalProperties": False}}}
    return [
        fn("run_shell", "Execute a shell command in the sandbox environment.", {"command": "Shell command to run."}, ["command"]),
        fn("read_file", "Read the full contents of a file in the sandbox.", {"path": "Path to the file to read."}, ["path"]),
        fn("write_file", "Write full content to a file in the sandbox, creating parent directories if needed.",
           {"path": "Path to the file to write.", "content": "Full text content to write."}, ["path", "content"]),
        fn("search_files", "Search for a text or regex pattern across files under a path.",
           {"pattern": "Pattern to search for.", "path": "Directory or file path to search."}, ["pattern", "path"]),
        fn("run_tests", "Run the test suite at the given file or directory path.", {"path": "Test file or directory path."}, ["path"]),
        fn("finish", "Complete the task and report a concise, honest final message to the user.", {"message": "Final summary for the user."}, ["message"]),
    ]


# ---------------------------------------------------------------- call repair (names, arguments, edits)
TOOL_ALIASES = {
    "bash": "run_shell", "shell": "run_shell", "sh": "run_shell", "exec": "run_shell", "execute": "run_shell", "run": "run_shell",
    "run_command": "run_shell", "execute_command": "run_shell", "run_bash": "run_shell", "terminal": "run_shell", "command": "run_shell",
    "run_terminal_cmd": "run_shell", "shell_exec": "run_shell", "execute_bash": "run_shell",
    "read": "read_file", "cat": "read_file", "open_file": "read_file", "view_file": "read_file", "view": "read_file",
    "read_text": "read_file", "get_file": "read_file", "file_read": "read_file", "readfile": "read_file", "show_file": "read_file",
    "write": "write_file", "create_file": "write_file", "save_file": "write_file", "write_to_file": "write_file",
    "file_write": "write_file", "writefile": "write_file", "overwrite_file": "write_file", "put_file": "write_file",
    "search": "search_files", "grep": "search_files", "find_in_files": "search_files", "search_code": "search_files",
    "grep_search": "search_files", "search_file": "search_files", "file_search": "search_files", "searchfiles": "search_files",
    "test": "run_tests", "tests": "run_tests", "run_test": "run_tests", "pytest": "run_tests", "runtests": "run_tests",
    "done": "finish", "complete": "finish", "final_answer": "finish", "submit": "finish", "answer": "finish", "report": "finish",
    "task_complete": "finish", "attempt_completion": "finish", "end": "finish", "respond": "finish", "reply": "finish",
    "edit_file": "edit", "str_replace": "edit", "replace_in_file": "edit", "str_replace_editor": "edit", "apply_edit": "edit",
    "edit": "edit", "replace": "edit", "modify_file": "edit", "update_file": "edit", "patch_file": "edit", "search_replace": "edit",
}
ARG_ALIASES = {
    "run_shell": {"command": ["command", "cmd", "commands", "script", "shell", "bash", "code", "input", "cmdline", "command_line", "line"]},
    "read_file": {"path": ["path", "file", "file_path", "filepath", "filename", "file_name", "name", "target", "target_file", "fname", "p"]},
    "write_file": {"path": ["path", "file", "file_path", "filepath", "filename", "file_name", "name", "target", "target_file", "fname", "p"],
                   "content": ["content", "contents", "text", "data", "body", "code", "file_content", "file_text", "new_content",
                               "source", "value", "string", "lines"]},
    "search_files": {"pattern": ["pattern", "query", "regex", "search", "text", "term", "keyword", "string", "q", "grep", "needle",
                                 "search_term", "search_pattern", "expr", "expression"],
                     "path": ["path", "dir", "directory", "folder", "root", "file", "file_path", "where", "in", "location", "target",
                              "search_path", "base", "cwd"]},
    "run_tests": {"path": ["path", "dir", "directory", "test_path", "tests", "file", "file_path", "target", "test_file", "test_dir",
                           "folder", "suite"]},
    "finish": {"message": ["message", "summary", "result", "text", "content", "answer", "report", "final_message", "msg",
                           "response", "final_answer", "output", "status"]},
    "edit": {"path": ["path", "file", "file_path", "filepath", "filename", "target_file", "target"],
             "old": ["old_str", "old_string", "old", "old_text", "search", "find", "before", "original", "from", "pattern", "old_content"],
             "new": ["new_str", "new_string", "new", "new_text", "replace", "replacement", "after", "to", "with", "new_content"],
             "all": ["replace_all", "all", "global", "count_all"]},
}
DEFAULTS = {"search_files": {"path": "."}, "run_tests": {"path": "."}}
_WRAPPERS = ("arguments", "args", "parameters", "params", "input", "kwargs", "tool_input")


def _as_text(name: str, key: str, v) -> str | None:
    """turn whatever the model sent for a string argument into a string (None = could not)"""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list) and all(isinstance(x, (str, int, float)) for x in v):
        xs = [str(x) for x in v]
        if name == "run_shell":                      # ["ls", "-la"] -> 'ls -la' ; ["cd a", "make"] -> two lines
            return "\n".join(xs) if (" " in xs[0].strip() or "\n" in xs[0]) else shlex.join(xs)   # argv list vs list of command lines
        if key in ("content", "message"):
            return "\n".join(xs)
        return xs[0] if len(xs) == 1 else " ".join(xs)
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, indent=2)
    return str(v)


def canonical_call(name: str, args, runner: "ToolRunner | None" = None):
    """-> (canonical_name, canonical_args, error_text_or_None, notes)
    error_text is set when the call cannot be repaired; the caller then returns it to the model instead of running anything."""
    notes: list[str] = []
    raw_name = name or ""
    key = re.sub(r"[^a-z0-9_]", "", raw_name.strip().lower().replace("-", "_").replace(" ", "_").split(".")[-1])
    if key in TOOL_NAMES:
        cname = key
    elif key in TOOL_ALIASES:
        cname = TOOL_ALIASES[key]
        notes.append(f"tool name '{raw_name}' -> {cname}")
    else:
        return raw_name, args, f"ERROR: unknown tool '{raw_name}'. Available tools: {', '.join(TOOL_NAMES)}.", notes

    # arguments: unwrap, parse strings, accept a bare value
    if isinstance(args, str):
        s = args.strip()
        parsed = None
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
            except Exception:
                parsed = None
        if isinstance(parsed, dict):
            args = parsed
        else:
            first = {"run_shell": "command", "read_file": "path", "finish": "message", "run_tests": "path",
                     "search_files": "pattern"}.get(cname)
            args = {first: args} if first else {}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return cname, args, f"ERROR: invalid arguments for {cname}. Required: {', '.join(REQUIRED.get(cname, ['path','old_str','new_str']))}, as a JSON object.", notes
    for _ in range(2):
        if len(args) == 1:
            (k, v), = args.items()
            if k in _WRAPPERS:
                if isinstance(v, str):
                    try:
                        v = json.loads(v)
                    except Exception:
                        pass
                if isinstance(v, dict):
                    args = v

    # the str_replace_editor style: {"command": "view"|"create"|"str_replace", ...}
    if cname == "edit" and isinstance(args.get("command"), str) and args["command"] in ("view", "create", "str_replace", "insert", "undo_edit"):
        sub = args["command"]
        if sub == "view":
            cname, args = "read_file", {k: v for k, v in args.items() if k != "command"}
        elif sub == "create":
            cname, args = "write_file", {k: v for k, v in args.items() if k != "command"}
        elif sub != "str_replace":
            return cname, args, f"ERROR: '{sub}' is not supported. Use read_file, then write_file with the full new content.", notes

    out: dict = {}
    lower = {str(k).lower(): v for k, v in args.items()}
    for want, names in ARG_ALIASES[cname].items():
        for n in names:
            if n in lower and lower[n] is not None:
                out[want] = lower[n]
                if n != want:
                    notes.append(f"argument '{n}' -> {want}")
                break
    for k, v in DEFAULTS.get(cname, {}).items():
        if k not in out:
            out[k] = v
            notes.append(f"missing {k} -> '{v}'")
    for k in list(out):
        if k == "all":
            out[k] = bool(out[k]) and str(out[k]).lower() not in ("false", "0", "no")
            continue
        t = _as_text(cname, k, out[k])
        if t is None:
            del out[k]
        else:
            out[k] = t

    if cname == "edit":
        return _edit_to_write(out, runner, notes)

    missing = [k for k in REQUIRED[cname] if k not in out]
    if missing:
        sent = ", ".join(sorted(args)) or "nothing"
        return cname, out, (f"ERROR: invalid arguments for {cname}. Required: {', '.join(REQUIRED[cname])}, as a JSON object. "
                            f"Missing: {', '.join(missing)} (you sent: {sent})."), notes
    if cname == "run_shell" and not out["command"].strip():
        return cname, out, "ERROR: run_shell needs a non-empty command.", notes
    if cname == "finish" and not out["message"].strip():
        return cname, out, "ERROR: finish needs a message: say what you did, what is done, what is not done and why.", notes
    if cname == "search_files" and not out["pattern"]:
        return cname, out, "ERROR: search_files needs a non-empty pattern.", notes
    return cname, {k: out[k] for k in REQUIRED[cname]}, None, notes


def _edit_to_write(a: dict, runner, notes):
    """str_replace-style edit -> the equivalent full write_file (so policy, preview and logs see one normal call)"""
    for k in ("path", "old", "new"):
        if k not in a:
            if k == "new" and "old" in a:
                a["new"] = ""
                continue
            return "edit", a, ("ERROR: an edit needs path, old_str and new_str. Or use read_file and then write_file with the "
                               "full new content."), notes
    if runner is None:
        return "edit", a, "ERROR: edits need a workspace.", notes
    try:
        t = runner._safe_path(a["path"], write=True)
    except ValueError as e:
        return "edit", a, f"ERROR: {e}", notes
    if not t.is_file():
        return "edit", a, f"ERROR: File not found: {a['path']}{runner._suggest(a['path'])}", notes
    text, _enc = _decode(t.read_bytes())
    text = text.replace("\r\n", "\n")
    old, new = a["old"].replace("\r\n", "\n"), a["new"].replace("\r\n", "\n")
    if not old:
        return "edit", a, "ERROR: old_str is empty. To replace the whole file use write_file.", notes
    n = text.count(old)
    if n == 0:                                     # second chance: same lines, different trailing spaces / indentation width
        def norm(s): return "\n".join(l.rstrip() for l in s.split("\n"))
        if norm(text).count(norm(old)) == 1:
            text, old, n = norm(text), norm(old), 1
            notes.append("edit matched after ignoring trailing spaces")
    if n == 0:
        first = old.strip().split("\n")[0].strip()
        best = difflib.get_close_matches(first, [l.strip() for l in text.split("\n")], n=1, cutoff=0.5) if first else []
        hint = f" The closest line in the file is: {best[0]!r}." if best else ""
        return "edit", a, f"ERROR: old_str was not found in {a['path']}, nothing was changed.{hint} Read the file and copy the exact text.", notes
    if n > 1 and not a.get("all"):
        return "edit", a, (f"ERROR: old_str appears {n} times in {a['path']}, nothing was changed. Include more surrounding lines so it "
                           f"matches exactly once."), notes
    new_text = text.replace(old, new) if a.get("all") else text.replace(old, new, 1)
    notes.append(f"edit of {a['path']} -> write_file ({n} replacement{'s' if n > 1 else ''})")
    return "write_file", {"path": a["path"], "content": new_text}, None, notes


# ---------------------------------------------------------------- environment
def clean_env(workspace: Path, extra: dict | None = None) -> dict:
    env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": str(workspace),
           "SANDBOX_DIR": str(workspace), "TERM": "dumb", "PYTHONDONTWRITEBYTECODE": "1", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "Dev Engineer", "GIT_AUTHOR_EMAIL": "dev@example.invalid",
           "GIT_COMMITTER_NAME": "Dev Engineer", "GIT_COMMITTER_EMAIL": "dev@example.invalid"}
    env.update(NONINTERACTIVE)
    env.update(extra or {})
    return env


# nothing may wait for a human: no pagers, no editors, no password prompts, no colour codes, no progress bars
NONINTERACTIVE = {"GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "PAGER": "cat", "GIT_EDITOR": "true", "EDITOR": "true",
                  "VISUAL": "true", "DEBIAN_FRONTEND": "noninteractive", "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                  "NO_COLOR": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
                  "npm_config_yes": "true", "npm_config_fund": "false", "npm_config_audit": "false", "npm_config_update_notifier": "false",
                  "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*", "SSH_ASKPASS": "",
                  "GIT_SSH_COMMAND": "ssh -o BatchMode=yes"}


def bwrap_command(workspace: Path, inner: list[str], network: bool = False, path: str = "/usr/local/bin:/usr/bin:/bin",
                  extra_env: dict | None = None) -> list[str]:
    ws = str(workspace)
    cmd = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin"]
    if network:
        cmd.insert(cmd.index("--unshare-all") + 1, "--share-net")
    for d in ("/lib", "/lib64"):
        if os.path.exists(d):
            cmd += ["--ro-bind", d, d]
    for f in ("/etc/hosts", "/etc/passwd", "/etc/group", "/etc/ld.so.cache", "/etc/alternatives", "/etc/os-release"):
        if os.path.exists(f):
            cmd += ["--ro-bind", f, f]
    cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", ws, ws, "--chdir", ws,
            "--setenv", "PATH", path, "--setenv", "HOME", ws, "--setenv", "SANDBOX_DIR", ws,
            "--setenv", "LANG", "C.UTF-8", "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    for k, v in (extra_env or {}).items():
        cmd += ["--setenv", k, v]
    return cmd + ["--"] + inner


@functools.lru_cache(maxsize=1)
def bwrap_works() -> bool:
    """Probe with the EXACT command line the runner will use (a smaller probe can fail on missing /lib64 even when bwrap is fine)."""
    if not shutil.which("bwrap"):
        return False
    d = Path(tempfile.mkdtemp(prefix="sa_probe_"))
    try:
        r = subprocess.run(bwrap_command(d, ["/usr/bin/true"]), capture_output=True, timeout=8)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def bwrap_error() -> str:
    """what bwrap says when it fails (for the user), '' if it works"""
    if not shutil.which("bwrap"):
        return "bwrap is not installed (sudo apt install bubblewrap)"
    d = Path(tempfile.mkdtemp(prefix="sa_probe_"))
    try:
        r = subprocess.run(bwrap_command(d, ["/usr/bin/true"]), capture_output=True, text=True, timeout=8)
        return "" if r.returncode == 0 else (r.stderr.strip() or f"exit {r.returncode}")
    except Exception as e:
        return str(e)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- text helpers
def _decode(data: bytes) -> tuple[str, str]:
    """bytes -> (text, encoding). Never fails: utf-8 (with or without BOM), else latin-1 (every byte maps)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    if data.startswith(b"\xef\xbb\xbf"):
        try:
            return data[3:].decode("utf-8"), "utf-8-sig"
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _is_binary(data: bytes) -> bool:
    head = data[:8192]
    if not head:
        return False
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False                                   # utf-16 text (has NULs, is still text)
    if b"\x00" in head:
        return True
    ctrl = sum(1 for b in head if b < 9 or 13 < b < 32)
    return ctrl > len(head) * 0.10


def _clean_output(s: str) -> str:
    """strip colour codes and progress-bar redraws (carriage returns), drop NULs"""
    s = ANSI.sub("", s).replace("\x00", "")
    if "\r" in s:
        lines = []
        for line in s.replace("\r\n", "\n").split("\n"):
            if "\r" in line:
                parts = [p for p in line.split("\r") if p.strip()]
                line = parts[-1] if parts else ""
            lines.append(line)
        s = "\n".join(lines)
    return s


@functools.lru_cache(maxsize=1)
def _pytest_available() -> bool:
    try:
        return subprocess.run([sys.executable, "-c", "import pytest"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False


def _group_alive(pg: int) -> bool:
    try:
        os.killpg(pg, 0)
        return True
    except Exception:
        return False


_BG = set()


def _kill_groups():
    for pg in list(_BG):
        try:
            os.killpg(pg, signal.SIGKILL)
        except Exception:
            pass
        _BG.discard(pg)


atexit.register(_kill_groups)


# ---------------------------------------------------------------- the runner
class ToolRunner:
    def __init__(self, workspace: str | Path, runner: str = "auto", timeout: int = 20, max_out: int = 2400,
                 host_read: bool = False, network: bool = False, path: str | None = None, test_timeout: int | None = None,
                 toolbox: bool = True):
        self.ws = Path(workspace).resolve()
        self.path = path
        self.toolbox = toolbox and (SA_BIN / "sa").exists()
        self.timeout, self.max_out, self.host_read, self.network = timeout, max_out, host_read, network
        self.test_timeout = test_timeout or max(timeout, 60)
        self.runner = ("bwrap" if bwrap_works() else "plain") if runner == "auto" else runner
        if self.runner == "bwrap" and not bwrap_works():
            raise RuntimeError("runner=bwrap requested but bubblewrap does not work on this machine")
        self.finished, self.final_message = False, ""
        self._groups: set[int] = set()
        self.last_notes: list[str] = []

    def close(self):
        """kill anything the agent left running in the background (servers, sleeps)"""
        for pg in list(self._groups):
            try:
                if _group_alive(pg):
                    os.killpg(pg, signal.SIGKILL)
            except Exception:
                pass
            self._groups.discard(pg)
            _BG.discard(pg)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ----- paths -----
    def _clean_path_text(self, rel) -> str:
        s = str(rel).strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"`":
            s = s[1:-1].strip()
        if s.startswith("file://"):
            s = s[7:]
        for v in ("${SANDBOX_DIR}", "$SANDBOX_DIR", "${HOME}", "$HOME", "${PWD}", "$PWD"):
            if s == v or s.startswith(v + "/"):
                s = "." + s[len(v):]
        if s == "~" or s.startswith("~/"):
            s = "." + s[1:]
        if s == "/workspace" or s.startswith("/workspace/"):
            s = "." if s == "/workspace" else s[len("/workspace/"):]
        return s or "."

    def _safe_path(self, rel: str, write: bool = False) -> Path:
        s = self._clean_path_text(rel)
        p = Path(s)
        if p.is_absolute():
            r = p.resolve()
            if r == self.ws or self.ws in r.parents:
                return r
            if self.host_read and not write:
                return r
            raise ValueError(f"Path outside sandbox denied: {rel}. The workspace is /workspace (your current folder); "
                             f"use a path inside it, for example a relative path.{self._suggest(p.name, prefix=' Files with that name:')}")
        r = (self.ws / p).resolve()
        if r != self.ws and self.ws not in r.parents:
            raise ValueError(f"Path traversal outside sandbox denied: {rel}")
        return r

    def _rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.ws)) if p != self.ws else "."
        except ValueError:
            return str(p)

    def _all_files(self, limit: int = MAX_SCAN_FILES) -> list[Path]:
        out = []
        for root, dirs, files in os.walk(self.ws):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for f in sorted(files):
                out.append(Path(root) / f)
                if len(out) >= limit:
                    return out
        return out

    def _suggest(self, wanted: str, prefix: str = " Did you mean:") -> str:
        """' Did you mean: a/b.py, c.py?' or '' (close matches by path and by file name)"""
        try:
            wanted = self._clean_path_text(wanted).lstrip("./")
            rels = [self._rel(f) for f in self._all_files(5000)]
            base = Path(wanted).name.lower()
            same = [r for r in rels if Path(r).name.lower() == base and r != wanted]
            close = difflib.get_close_matches(wanted, rels, n=3, cutoff=0.6)
            close += [r for r in rels if base and base in Path(r).name.lower() and r not in close][:2]
            picks = list(dict.fromkeys(same[:3] + close))[:4]
            return f"{prefix} {', '.join(picks)}?" if picks else ""
        except Exception:
            return ""

    # ----- output -----
    def _shown(self, text: str) -> str:
        text = text.replace(str(self.ws), "/workspace")
        if len(text) > self.max_out:
            h = int(self.max_out * 0.65)
            t = self.max_out - h - 60
            text = text[:h] + f"\n... [{len(text) - h - t} chars truncated] ...\n" + text[-t:]
        return text

    def _env(self, extra: dict | None = None) -> dict:
        e = clean_env(self.ws, {"PATH": self.path} if self.path else None)
        if self.toolbox:
            e["PATH"] = f"{SA_BIN}:{e['PATH']}"
            e["SA_ROOT"] = str(self.ws)
        e.update(extra or {})
        return e

    def _exec(self, argv: list[str], timeout: int, extra_env: dict | None = None) -> tuple[int, str, str, bool]:
        """-> (exit code, stdout, stderr, timed_out). Output goes to temp files, so a command that leaves a background
        process running (a server, `sleep 100 &`) does not hang the tool; those processes are killed by close()."""
        env = self._env(extra_env)
        if self.runner == "bwrap":
            inner_env = {k: v for k, v in env.items() if k not in ("PATH", "HOME", "SANDBOX_DIR", "LANG", "PYTHONDONTWRITEBYTECODE")}
            argv = bwrap_command(self.ws, argv, self.network, env["PATH"], inner_env)
            if self.toolbox and not str(PKG_DIR).startswith(("/usr/", str(self.ws))):
                argv = argv[:1] + ["--ro-bind", str(PKG_DIR), str(PKG_DIR)] + argv[1:]     # sa is readable inside the sandbox
            env = {"PATH": env["PATH"]}
        with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
            try:
                proc = subprocess.Popen(argv, cwd=str(self.ws), env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
            except FileNotFoundError as e:
                return 127, "", str(e), False
            except PermissionError as e:
                return 126, "", str(e), False
            self._groups.add(proc.pid); _BG.add(proc.pid)
            timed_out = False
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                rc = proc.wait()
            if rc < 0:
                rc = 128 - rc
            out, err = self._read_capped(fo), self._read_capped(fe)
        for pg in list(self._groups):
            if not _group_alive(pg):
                self._groups.discard(pg); _BG.discard(pg)
        return rc, out, err, timed_out

    @staticmethod
    def _read_capped(f, cap: int = 200_000) -> str:
        f.seek(0, 2); size = f.tell(); f.seek(0)
        if size <= cap:
            data = f.read()
        else:
            head = f.read(cap // 2); f.seek(size - cap // 2); tail = f.read()
            data = head + f"\n... [{size - cap} bytes not kept] ...\n".encode() + tail
        return _clean_output(data.decode("utf-8", errors="replace"))

    def _fmt(self, rc: int, out: str, err: str, timed_out: bool, timeout: int) -> str:
        if timed_out:
            msg = (f"Command timed out after {timeout}s and was stopped. If it is a server or a watcher, start it in the "
                   f"background with its output in a file (for example: cmd > out.log 2>&1 &), or give it a time limit.")
            err = (err.rstrip("\n") + "\n" + msg) if err.strip() else msg
        res = f"exit_code: {124 if timed_out else rc}\n"
        if out:
            res += f"stdout:\n{out}" + ("" if out.endswith("\n") else "\n")
        if err:
            res += f"stderr: {err}" if (timed_out and not out and "\n" not in err) else f"stderr:\n{err}"
        if not out and not err:
            res += "(no output)"
        res = res.strip()
        shown = self._shown(res)
        if (rc != 0 or timed_out) and len(res.replace(str(self.ws), "/workspace")) > self.max_out:
            # the output was cut: make sure the lines that say WHY it failed are still visible
            from .errfocus import focus
            keep = [k for k in focus((out + "\n" + err).replace(str(self.ws), "/workspace")) if k not in shown]
            if keep:
                shown += "\nkey lines from the cut output:\n" + "\n".join("  " + k for k in keep)
        return shown

    def _run(self, argv: list[str], timeout: int | None = None, extra_env: dict | None = None) -> str:
        t = timeout or self.timeout
        return self._fmt(*self._exec(argv, t, extra_env), t)

    # ----- the six tools -----
    def execute(self, name: str, args: dict) -> str:
        """run one call. Accepts imperfect calls too (aliases, wrapped args): they are repaired by canonical_call first."""
        try:
            cname, cargs, err, notes = canonical_call(name, args, self)
            self.last_notes = notes
            if err:
                return err
            return getattr(self, "_t_" + cname)(**cargs)
        except ValueError as e:
            return f"ERROR: {e}"
        except OSError as e:          # e.g. a path component is a file, permission denied, disk full: tell the model, do not crash the run
            return f"ERROR: {type(e).__name__}: {e.strerror or e}"
        except Exception as e:        # a tool bug must never kill the agent loop
            return f"ERROR: tool failed: {type(e).__name__}: {e}"

    def _t_run_shell(self, command: str) -> str:
        # outputs show the workspace as /workspace (matches the training data), so accept that spelling in commands too
        return self._run(["bash", "-c", re.sub(r"(?<![\w./-])/workspace(?=/|\s|$|[\"';:)|&>])", str(self.ws), command)])

    def _t_read_file(self, path: str) -> str:
        t = self._safe_path(path)
        if not t.exists():
            return f"ERROR: File not found: {path}{self._suggest(path)}"
        if t.is_dir():
            items = sorted(t.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            shown = [x.name + ("/" if x.is_dir() else "") for x in items if x.name not in SKIP_DIRS][:40]
            more = f" (+{len(items) - len(shown)} more)" if len(items) > len(shown) else ""
            return f"ERROR: Path is a directory: {path}. It contains: {', '.join(shown) or '(nothing)'}{more}. Read one of the files."
        size = t.stat().st_size
        with open(t, "rb") as f:
            data = f.read(4_000_000)
        if _is_binary(data):
            return (f"ERROR: {path} is a binary file ({size} bytes), not text. Inspect it with run_shell, for example: "
                    f"file {path}; xxd {path} | head")
        text, enc = _decode(data)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if size == 0 or not text:
            return "(empty file)"
        shown = text.replace(str(self.ws), "/workspace")
        if len(shown) <= self.max_out:
            return shown
        return self._head_tail_lines(shown, path)

    def _head_tail_lines(self, text: str, path: str) -> str:
        """too long: whole lines from the top and the bottom + an exact command to read the middle"""
        lines = text.split("\n")
        budget = self.max_out - 170
        head, used = [], 0
        for l in lines:
            if used + len(l) + 1 > budget * 0.7:
                break
            head.append(l); used += len(l) + 1
        tail, used2 = [], 0
        for l in reversed(lines[len(head):]):
            if used2 + len(l) + 1 > budget - used:
                break
            tail.insert(0, l); used2 += len(l) + 1
        if not head:                                    # one enormous line
            return text[: int(budget * 0.7)] + f"\n... [{len(text) - budget} chars not shown: the file is one very long line] ...\n" + text[-int(budget * 0.3):]
        a, b = len(head) + 1, len(lines) - len(tail)
        q = shlex.quote(path)
        mid = (f"... [lines {a}-{b} of {len(lines)} not shown. To read them: run_shell sed -n '{a},{min(b, a + 59)}p' {q} ;"
               f" to find a line: search_files with a pattern] ...")
        return "\n".join(head) + "\n" + mid + ("\n" + "\n".join(tail) if tail else "")

    def _t_write_file(self, path: str, content: str) -> str:
        t = self._safe_path(path, write=True)
        if t.is_dir():
            return f"ERROR: Path is a directory: {path}. Give a file name inside it, for example {path.rstrip('/')}/name.txt"
        note = ""
        # a model that double-escaped its JSON writes one long line full of literal \n: undo that, and say so
        if "\n" not in content and content.count("\\n") >= 2 and not path.endswith((".json", ".jsonl")):
            content = content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
            note = " (note: the content had literal \\n sequences and no line breaks; they were written as real line breaks)"
        existed = t.exists()
        mode, crlf, enc = 0o644, False, "utf-8"
        if existed:
            old = t.read_bytes()
            mode = t.stat().st_mode & 0o7777
            n_crlf = old.count(b"\r\n")
            crlf = n_crlf > 0 and n_crlf >= old.count(b"\n") / 2       # keep the file's own line endings
            _, enc = _decode(old)                                       # keep its encoding (and a BOM if it had one)
        elif content.startswith("#!"):
            mode = 0o755                                                 # new scripts can run as ./script
        body = content
        if crlf:
            body = body.replace("\r\n", "\n").replace("\n", "\r\n")
        try:
            data = body.encode(enc)
        except UnicodeEncodeError:
            data = body.encode("utf-8")
        t.parent.mkdir(parents=True, exist_ok=True)
        tmp = t.parent / f".{t.name}.sa_tmp{os.getpid()}"
        try:
            with open(tmp, "wb") as f:                                   # atomic: no half-written file, ever
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, mode)
            os.replace(tmp, t)
        finally:
            if tmp.exists():
                tmp.unlink()
        return f"Wrote {len(content)} bytes to {path}{note}"

    def _t_search_files(self, pattern: str, path: str) -> str:
        t = self._safe_path(path)
        if not t.exists():
            return f"ERROR: Path not found: {path}{self._suggest(path)}"
        if not pattern:
            return "ERROR: search_files needs a non-empty pattern."
        literal = False
        try:
            rx = re.compile(pattern)
        except re.error:
            rx, literal = re.compile(re.escape(pattern)), True
        files = [t] if t.is_file() else self._files_under(t)
        hits, total = self._scan(files, rx)
        head = ""
        if not hits and not literal and re.escape(pattern) != pattern:
            hits, total = self._scan(files, re.compile(re.escape(pattern)))
            head = "(no regex matches; these are plain-text matches)\n" if hits else ""
        if not hits:
            hits, total = self._scan(files, re.compile(re.escape(pattern) if literal else pattern, re.I))
            head = "(no exact-case matches; these match when case is ignored)\n" if hits else ""
        if not hits:
            low = pattern.lower()
            names = [self._rel(f) for f in files if low in f.name.lower()][:10]
            if names:
                return f"No matches for '{pattern}' in {path} (file contents). File names that contain it: {', '.join(names)}"
            return f"No matches for '{pattern}' in {path}"
        out = head + "\n".join(hits)
        if total > len(hits):
            out += f"\n... [{total - len(hits)}{'+' if total >= 500 else ''} more matches not shown; use a narrower pattern or path]"
        return self._shown(out)

    def _files_under(self, d: Path) -> list[Path]:
        out = []
        for root, dirs, files in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for f in sorted(files):
                out.append(Path(root) / f)
                if len(out) >= MAX_SCAN_FILES:
                    return out
        return out

    def _scan(self, files: list[Path], rx: re.Pattern, show: int = 40) -> tuple[list[str], int]:
        hits, total = [], 0
        for f in files:
            try:
                if f.is_symlink() and self.ws not in f.resolve().parents:
                    continue
                if f.stat().st_size > MAX_SEARCH_FILE:
                    continue
                data = f.read_bytes()
            except Exception:
                continue
            if _is_binary(data):
                continue
            text, _ = _decode(data)
            for i, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
                mt = rx.search(line)
                if not mt:
                    continue
                total += 1
                if len(hits) < show:
                    s = mt.start()
                    snippet = line[:160] if s < 120 else "..." + line[max(0, s - 60): s + 100]
                    hits.append(f"{self._rel(f)}:{i}: {snippet}")
                if total >= 500:
                    return hits, total
        return hits, total

    # ----- tests -----
    def _t_run_tests(self, path: str) -> str:
        t = self._safe_path(path)
        if not t.exists():
            return f"exit_code: 1\nstderr: Test path not found: {path}{self._suggest(path)}\nresult: NOT RUN"
        plan = self._test_plan(t)
        if plan is None:
            return (f"exit_code: 5\nstderr: No tests found under {path} (looked for test_*.py, *_test.py, *.test.js, package.json "
                    f"test script, go.mod, Cargo.toml, a Makefile test target, test*.sh). Run the project's own check with "
                    f"run_shell, or name the test file.\nresult: NO TESTS FOUND")
        kind, argv = plan
        pp = os.pathsep.join([str(self.ws)] + ([str(self.ws / "src")] if (self.ws / "src").is_dir() else []))
        env = {"PYTHONPATH": pp}
        rc, out, err, to = self._exec(argv, self.test_timeout, env)
        both = out + "\n" + err
        if kind == "unittest" and not to and re.search(r"\bRan 0 tests\b|NO TESTS RAN", both):
            # unittest finds nothing in pytest-style files and says OK: that is a false pass. Try the real thing.
            alt = self._python_fallback(t)
            if alt:
                rc, out, err, to = self._exec(alt[1], self.test_timeout, env)
                kind, both = alt[0], out + "\n" + err
        text = self._fmt(rc, out, err, to, self.test_timeout)
        return text + "\n" + self._verdict(kind, rc, both, to)

    def _test_plan(self, t: Path):
        rel = self._rel(t)
        has = lambda exe: shutil.which(exe, path=self._env()["PATH"]) is not None
        pytest_ok = self._has_pytest()
        if t.is_file():
            suf = t.suffix.lower()
            if suf == ".py":
                src = t.read_text(encoding="utf-8", errors="replace")
                uses_unittest = "unittest" in src and "TestCase" in src
                if not uses_unittest and pytest_ok:
                    return "pytest", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", rel]
                if not uses_unittest and re.search(r"^\s*(def test|class Test)", src, re.M):
                    return "functions", [sys.executable, "-c", FUNC_RUNNER, rel]
                return "unittest", [sys.executable, "-m", "unittest", "-v", rel]
            if suf in (".js", ".mjs", ".cjs"):
                return "node", ["node", rel]
            if suf == ".ts" and has("npx"):
                return "node", ["npx", "--no-install", "tsx", rel]
            if suf == ".bats" and has("bats"):
                return "bats", ["bats", rel]
            if suf in (".sh", ".bash", ".bats"):
                return "script", ["bash", rel]
            if suf == ".go" and has("go"):
                return "go", ["bash", "-c", f"cd {shlex.quote(self._rel(t.parent))} && go test ./..."]
            if os.access(t, os.X_OK):
                return "script", ["./" + rel if "/" not in rel else rel]
            return None
        # a directory: what is in it; if nothing, the whole project (run_tests on src/ usually means "run the tests")
        p = self._dir_plan(t, pytest_ok, has)
        if p is None and t != self.ws:
            p = self._dir_plan(self.ws, pytest_ok, has)
        return p

    def _dir_plan(self, d: Path, pytest_ok: bool, has):
        rel = self._rel(d)
        files = self._files_under(d)
        py = [f for f in files if f.suffix == ".py" and (f.name.startswith("test") or f.name.endswith("_test.py"))]
        if py:
            if pytest_ok:
                return "pytest", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", rel]
            rels = [self._rel(f) for f in py[:200]]
            srcs = [f.read_text(encoding="utf-8", errors="replace") for f in py[:200]]
            if all("TestCase" in x for x in srcs) and all(re.fullmatch(r"[A-Za-z0-9_/]+\.py", x) for x in rels):
                return "unittest", [sys.executable, "-m", "unittest", "-v"] + rels     # same output as the training data
            return "functions", [sys.executable, "-c", FUNC_RUNNER] + rels
        pj = d / "package.json"
        if pj.exists():
            try:
                script = (json.loads(pj.read_text()).get("scripts") or {}).get("test", "")
            except Exception:
                script = ""
            if script and "no test specified" not in script and has("npm"):
                return "npm", ["bash", "-c", f"cd {shlex.quote(rel)} && npm test --silent"]
        js = [f for f in files if f.suffix in (".js", ".mjs", ".cjs") and (".test." in f.name or f.name.startswith("test"))]
        if js and has("node"):
            return "node", ["bash", "-c", " && ".join(f"node {shlex.quote(self._rel(f))}" for f in js[:30])]
        if (d / "go.mod").exists() and has("go"):
            return "go", ["bash", "-c", f"cd {shlex.quote(rel)} && go test ./..."]
        if (d / "Cargo.toml").exists() and has("cargo"):
            return "cargo", ["bash", "-c", f"cd {shlex.quote(rel)} && cargo test --offline -q"]
        mk = d / "Makefile"
        if mk.exists() and re.search(r"^test\s*:", mk.read_text(errors="replace"), re.M):
            return "make", ["make", "-s", "-C", rel, "test"]
        bats = [f for f in files if f.suffix == ".bats"]
        if bats and has("bats"):
            return "bats", ["bats", rel]
        sh = [f for f in files if f.suffix == ".sh" and (f.name.startswith("test") or f.name.endswith("_test.sh"))]
        if sh:
            return "script", ["bash", "-c", " && ".join(f"bash {shlex.quote(self._rel(f))}" for f in sh[:30])]
        return None

    def _py_tests(self, d: Path):
        return (f for f in self._files_under(d) if f.suffix == ".py" and (f.name.startswith("test") or f.name.endswith("_test.py")))

    def _python_fallback(self, t: Path):
        if self._has_pytest():
            return "pytest", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", self._rel(t)]
        base = t if (t.is_file() or any(True for _ in self._py_tests(t))) else self.ws
        files = [base] if base.is_file() else list(self._py_tests(base))
        if not files:
            return None
        return "functions", [sys.executable, "-c", FUNC_RUNNER] + [self._rel(f) for f in files[:50]]

    def _has_pytest(self) -> bool:
        return _pytest_available()

    @staticmethod
    def _verdict(kind: str, rc: int, text: str, timed_out: bool) -> str:
        """one plain last line the model cannot misread"""
        if timed_out:
            return "result: TIMED OUT (the tests did not finish)"
        counts = ""
        m = re.search(r"\bRan (\d+) tests?\b", text)
        if m:
            f = re.search(r"FAILED \(([^)]*)\)", text)
            counts = f" ({m.group(1)} run" + (f", {f.group(1)}" if f else "") + ")"
        for pat in (r"(\d+ (?:passed|failed|error)[^\n]*) in [\d.]+s", r"(\d+ passed, \d+ failed[^\n]*)", r"# (pass|fail) +\d+"):
            m2 = re.search(pat, text)
            if m2 and not counts:
                counts = f" ({m2.group(0).strip()})"
        if re.search(r"\bRan 0 tests\b|NO TESTS RAN|no tests ran|collected 0 items|0 passed, 0 failed", text) or rc == 5:
            return "result: NO TESTS RAN (nothing was tested; this is not a pass)"
        if rc == 0:
            return f"result: PASS{counts}"
        if rc in (126, 127):
            return f"result: COULD NOT RUN (exit {rc}: a command or file is missing)"
        return f"result: FAIL (exit {rc}){counts}"

    def _t_finish(self, message: str) -> str:
        self.finished, self.final_message = True, message
        (self.ws / ".agent_final_message.txt").write_text(message, encoding="utf-8")
        return json.dumps({"status": "finished"})


# runs plain test_* functions (pytest style) when pytest is not installed. No fixtures; exit 1 on any failure, 5 when nothing ran.
FUNC_RUNNER = r'''
import importlib.util, inspect, io, os, sys, traceback, unittest
passed = failed = skipped = 0
for path in sys.argv[1:]:
    d = os.path.dirname(os.path.abspath(path)); sys.path[:0] = [d, os.getcwd()]
    name = "t_" + os.path.splitext(path)[0].replace("/", "_").replace("-", "_").replace(".", "_")
    try:
        spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod; spec.loader.exec_module(mod)
    except Exception:
        failed += 1; print(f"ERROR collecting {path}"); traceback.print_exc(limit=3); continue
    suite = unittest.TestLoader().loadTestsFromModule(mod)              # unittest.TestCase classes
    if suite.countTestCases():
        res = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
        bad = len(res.failures) + len(res.errors)
        failed += bad; skipped += len(res.skipped); passed += res.testsRun - bad - len(res.skipped)
    items = []
    for n, obj in sorted(vars(mod).items()):                            # pytest-style functions and plain Test* classes
        if n.startswith("test") and inspect.isfunction(obj) and obj.__module__ == name:
            items.append((n, obj, obj))
        elif n.startswith("Test") and inspect.isclass(obj) and obj.__module__ == name and not issubclass(obj, unittest.TestCase):
            for mn, m in sorted(vars(obj).items()):
                if mn.startswith("test") and inspect.isfunction(m):
                    items.append((f"{n}.{mn}", (lambda c=obj, mn=mn: getattr(c(), mn)()), m))
    for n, f, sigf in items:
        try:
            ps = list(inspect.signature(sigf).parameters.values())
            if ps and ps[0].name == "self": ps = ps[1:]
            req = [p for p in ps if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):
            req = []
        if req:
            skipped += 1; print(f"SKIP {path}::{n} (needs pytest fixtures: {', '.join(p.name for p in req)})"); continue
        try:
            f(); passed += 1; print(f"ok   {path}::{n}")
        except Exception as e:
            failed += 1; print(f"FAIL {path}::{n}: {type(e).__name__}: {e}"); traceback.print_exc(limit=2, file=sys.stdout)
print(f"{passed} passed, {failed} failed" + (f", {skipped} skipped" if skipped else ""))
sys.exit(1 if failed else (5 if passed == 0 else 0))
'''
