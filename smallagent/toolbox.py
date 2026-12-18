#!/usr/bin/env python3
"""sa: the agent's toolbox. About 100 small, exact tools behind ONE command, reached through run_shell.

  sa help                 categories and every tool name
  sa help <tool|category> usage, what it does, an example
  sa <tool> [args] [--opt value] [--flag]

Why one command and not 100 tool schemas: every schema costs prompt tokens on every step (100 would not fit in the
4k-token conversations the model was trained on). `sa` costs nothing until it is used.

Rules every tool follows (tests: tests/test_toolbox.py):
  * Only the workspace: every path is resolved and must stay inside the current folder (or $SA_ROOT).
    `/workspace/...` is accepted. Symlinks out are refused. Writes into .git/ are refused.
  * Writes are atomic (temp file + rename), keep the file's line endings, encoding and permissions,
    and save a backup first: `sa undo` reverts the last change, `sa history` lists them.
  * `sa rm` never deletes: it moves the file to .sa/trash (undo brings it back).
  * Output is short and exact: lines start with the file and line number where it matters, long lists end with
    "... N more". The first line of an error is "error: ...". Exit codes: 0 ok, 1 failed or not found, 2 bad usage.
  * Standard library only, Python 3.10+, no network. Optional extras (PyYAML, git, node, openssl) are used when present
    and the tool says so plainly when they are not.
"""
from __future__ import annotations

import ast
import base64
import csv
import datetime as dt
import difflib
import fnmatch
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import stat as _stat
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

TOOLS: dict[str, dict] = {}
CATS = ["files", "edit", "search", "data", "code", "git", "ops", "safety", "text"]
CAT_HELP = {"files": "look at files and folders (read only)", "edit": "change files safely (backup + undo)",
            "search": "find text, definitions and uses", "data": "json, yaml, toml, ini, .env, csv, xml, sqlite",
            "code": "check and understand code, run one test", "git": "read the repository; restore a file",
            "ops": "cron, systemd, compose, Dockerfile, logs, ports, machine facts", "safety": "secrets, permissions, risky scripts, backups",
            "text": "small exact helpers: dates, hashes, semver, regex, maths"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
             ".idea", ".cache", ".sa", ".next", ".terraform", ".gradle"}
LIMIT = 60


class Fail(Exception):
    def __init__(self, msg, code=1):
        super().__init__(msg)
        self.code = code


def tool(name, cat, usage, doc, example, writes=(), vopts=()):
    """writes: indexes of positional args that are files this tool changes (the safety policy checks them)."""
    def deco(f):
        TOOLS[name] = dict(f=f, cat=cat, usage=usage, doc=doc, example=example, writes=tuple(writes), vopts=set(vopts))
        return f
    return deco


# ============================================================ paths, reading, writing, journal
def root() -> Path:
    return Path(os.environ.get("SA_ROOT") or os.getcwd()).resolve()


def P(p: str, write=False, must_exist=True, kind=None) -> Path:
    s = str(p).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"`":
        s = s[1:-1]
    if s == "/workspace" or s.startswith("/workspace/"):
        s = "." + s[len("/workspace"):]
    if s == "~" or s.startswith("~/"):
        s = "." + s[1:]
    r = root()
    x = (Path.cwd() / s).resolve() if not os.path.isabs(s) else Path(s).resolve()
    if x != r and r not in x.parents:
        raise Fail(f"{p} is outside the workspace (only paths inside {disp(r)} are allowed)")
    rel = x.relative_to(r).parts
    if write and rel and rel[0] in (".git", ".sa"):
        raise Fail(f"{p}: writing inside {rel[0]}/ is not allowed")
    if must_exist and not x.exists():
        raise Fail(f"{p}: not found" + suggest(s))
    if kind == "file" and x.exists() and not x.is_file():
        raise Fail(f"{p}: is a folder, not a file")
    if kind == "dir" and x.exists() and not x.is_dir():
        raise Fail(f"{p}: is a file, not a folder")
    return x


def disp(p: Path) -> str:
    r = root()
    try:
        return "/workspace" if p == r else str(p.relative_to(r))
    except ValueError:
        return str(p)


def suggest(s: str) -> str:
    try:
        base = Path(s).name.lower()
        names = [disp(f) for f in walk(root(), 4000)]
        hits = [n for n in names if Path(n).name.lower() == base][:3] or difflib.get_close_matches(s.lstrip("./"), names, 3, 0.6)
        return f" (did you mean: {', '.join(hits)}?)" if hits else ""
    except Exception:
        return ""


def walk(d: Path, limit=20000, pattern=None):
    n = 0
    if d.is_file():
        yield d
        return
    for r_, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if pattern and not fnmatch.fnmatch(f, pattern):
                continue
            yield Path(r_) / f
            n += 1
            if n >= limit:
                return


def is_binary(b: bytes) -> bool:
    h = b[:8192]
    if h.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False
    return b"\x00" in h or (len(h) > 0 and sum(1 for c in h if c < 9 or 13 < c < 32) > len(h) * 0.1)


def decode(b: bytes):
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16"), "utf-16"
    if b.startswith(b"\xef\xbb\xbf"):
        return b[3:].decode("utf-8", "replace"), "utf-8-sig"
    try:
        return b.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return b.decode("latin-1"), "latin-1"


def read(p: Path) -> str:
    b = p.read_bytes()
    if is_binary(b):
        raise Fail(f"{disp(p)}: binary file ({len(b)} bytes)")
    return decode(b)[0].replace("\r\n", "\n")


def meta(p: Path):
    if not p.exists():
        return {"crlf": False, "enc": "utf-8", "mode": None}
    b = p.read_bytes()
    n = b.count(b"\r\n")
    return {"crlf": n > 0 and n >= b.count(b"\n") / 2, "enc": decode(b)[1], "mode": _stat.S_IMODE(p.stat().st_mode)}


def sa_dir() -> Path:
    d = root() / ".sa"
    d.mkdir(exist_ok=True)
    return d


def journal(path: Path, tool_name: str):
    """save what is there now, so `sa undo` can put it back"""
    d = sa_dir()
    (d / "backup").mkdir(exist_ok=True)
    jf = d / "journal.jsonl"
    n = sum(1 for _ in open(jf)) if jf.exists() else 0
    e = {"n": n + 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": tool_name, "path": disp(path)}
    if path.exists() and path.is_file():
        bk = d / "backup" / f"{n + 1:05d}_{path.name}"
        shutil.copy2(path, bk)
        e["backup"] = str(bk.relative_to(root()))
    elif path.exists():
        e["dir"] = True
    else:
        e["created"] = True
        top = _first_missing(path.parent)
        if top:
            e["mkdirs"] = disp(top)
    with open(jf, "a") as f:
        f.write(json.dumps(e) + "\n")


def _first_missing(d: Path):
    """the highest folder on the way to d that does not exist yet (None if d exists)"""
    top = None
    while not d.exists() and d != root():
        top, d = d, d.parent
    return top


def _remove_made_dirs(e):
    """undo: remove folders this change created, only if they are empty now"""
    if not e.get("mkdirs"):
        return
    top = root() / e["mkdirs"]
    for d in sorted([x for x in top.rglob("*") if x.is_dir()] + [top], key=lambda x: -len(x.parts)):
        try:
            d.rmdir()
        except OSError:
            pass


def write(p: Path, text: str, tool_name: str, quiet=False):
    m = meta(p)
    journal(p, tool_name)
    if m["crlf"]:
        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
    try:
        data = text.encode(m["enc"] if m["enc"] != "utf-16" else "utf-16")
    except UnicodeEncodeError:
        data = text.encode("utf-8")
    if m["enc"] == "utf-8-sig":
        data = b"\xef\xbb\xbf" + text.encode("utf-8")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.sa_tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, m["mode"] if m["mode"] is not None else (0o755 if text.startswith("#!") else 0o644))
    os.replace(tmp, p)


def show(lines, n=LIMIT, what="lines"):
    lines = list(lines)
    if not lines:
        return
    for l in lines[:n]:
        print(l)
    if len(lines) > n:
        print(f"... {len(lines) - n} more {what} (use --all or narrow it down)")


def nlim(o, d=LIMIT):
    return 10**9 if o.get("all") else int(o.get("n", d))


def diff_summary(old: str, new: str, name: str) -> str:
    d = list(difflib.unified_diff(old.splitlines(), new.splitlines(), name, name, n=0, lineterm=""))
    ch = [l for l in d[2:] if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    body = "\n".join(ch[:12]) + (f"\n... {len(ch) - 12} more changed lines" if len(ch) > 12 else "")
    return body


def changed(p: Path, old: str, new: str, what: str):
    print(f"ok: {disp(p)}: {what}")
    s = diff_summary(old, new, disp(p))
    if s:
        print(s)
    print("(undo with: sa undo)")


def keypath(s: str):
    """a.b[0].c  or  a.b.0.c  -> ['a','b',0,'c'];  quote keys with dots: a."x.y".c"""
    out = []
    for m in re.finditer(r'"([^"]*)"|\[(\d+)\]|([^.\[\]]+)', s):
        if m.group(1) is not None:
            out.append(m.group(1))
        elif m.group(2) is not None:
            out.append(int(m.group(2)))
        else:
            t = m.group(3)
            out.append(int(t) if t.isdigit() else t)
    return out


def dig(obj, path, create=False):
    cur = obj
    for i, k in enumerate(path):
        last = i == len(path) - 1
        if isinstance(cur, list):
            if not isinstance(k, int) or not -len(cur) <= k < len(cur):
                raise Fail(f"index {k!r} not in a list of {len(cur)}")
            if last:
                return cur, k
            cur = cur[k]
        elif isinstance(cur, dict):
            k = str(k) if str(k) in cur or not isinstance(k, int) else k
            if k not in cur:
                k = str(k)
                if k not in cur:
                    if create and not last:
                        cur[k] = {}
                    elif not (create and last):
                        near = difflib.get_close_matches(k, [str(x) for x in cur], 3, 0.5)
                        raise Fail(f"key {k!r} not found" + (f" (keys here: {', '.join(list(map(str, cur))[:12])})" if not near else f" (did you mean: {', '.join(near)}?)"))
            if last:
                return cur, k
            cur = cur[k]
        else:
            raise Fail(f"cannot go into {type(cur).__name__} at {k!r}")
    return None, None


def parse_value(v: str):
    try:
        return json.loads(v)
    except Exception:
        return v


def J(x):
    return json.dumps(x, ensure_ascii=False, indent=2) if isinstance(x, (dict, list)) else (json.dumps(x) if not isinstance(x, str) else x)


def run(argv, timeout=30, cwd=None):
    try:
        r = subprocess.run(argv, cwd=cwd or root(), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           errors="replace")
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        raise Fail(f"{argv[0]} is not installed on this machine")
    except subprocess.TimeoutExpired:
        raise Fail(f"{argv[0]} did not finish in {timeout}s")


def need(exe):
    if not shutil.which(exe):
        raise Fail(f"{exe} is not installed on this machine")


def git(*a, check=True):
    need("git")
    c, o, e = run(["git", *a])
    if check and c != 0:
        raise Fail((e or o).strip().split("\n")[0] or f"git {' '.join(a)} failed")
    return o


def text_files(path: Path, pattern=None):
    for f in walk(path, pattern=pattern):
        try:
            if f.is_symlink() and root() not in f.resolve().parents:
                continue
            if f.stat().st_size > 2_000_000:
                continue
            b = f.read_bytes()
        except Exception:
            continue
        if is_binary(b):
            continue
        yield f, decode(b)[0].replace("\r\n", "\n")


def human(n: float) -> str:
    for u in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}P"


# ============================================================ FILES (read only)
@tool("tree", "files", "tree [PATH] [--depth N] [--all]", "folder tree with sizes (skips .git, node_modules, caches)", "tree src --depth 2", vopts=("depth",))
def t_tree(a, o):
    base = P(a[0] if a else ".", kind="dir")
    depth = int(o.get("depth", 3))
    out = [disp(base) + "/"]
    def rec(d, pre, lvl):
        items = sorted([x for x in d.iterdir() if x.name not in SKIP_DIRS], key=lambda x: (not x.is_dir(), x.name))
        for i, x in enumerate(items):
            last = i == len(items) - 1
            if x.is_dir():
                out.append(f"{pre}{'└── ' if last else '├── '}{x.name}/")
                if lvl < depth:
                    rec(x, pre + ("    " if last else "│   "), lvl + 1)
            else:
                out.append(f"{pre}{'└── ' if last else '├── '}{x.name}  ({human(x.stat().st_size) if not x.is_symlink() else '-> ' + os.readlink(x)})")
    rec(base, "", 1)
    show(out, nlim(o, 120))


@tool("ls", "files", "ls [PATH]", "one folder: type, size, age, name (hidden files included)", "ls src")
def t_ls(a, o):
    d = P(a[0] if a else ".")
    items = [d] if d.is_file() else sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name))
    now = time.time()
    rows = []
    for x in items:
        st = x.lstat()
        kind = "link" if x.is_symlink() else "dir " if x.is_dir() else "exec" if os.access(x, os.X_OK) else "file"
        age = now - st.st_mtime
        ages = f"{age / 86400:.0f}d" if age > 86400 else f"{age / 3600:.0f}h" if age > 3600 else f"{age / 60:.0f}m"
        rows.append(f"{kind}  {human(st.st_size):>7}  {ages:>5}  {x.name}{'/' if x.is_dir() and not x.is_symlink() else ''}")
    show(rows, nlim(o, 200), "entries") if rows else print("(empty folder)")


@tool("find", "files", "find GLOB [PATH]", "files whose name matches a glob (*.py, test_*, Dockerfile*)", "find '*.py' src")
def t_find(a, o):
    if not a:
        raise Fail("usage: find GLOB [PATH]", 2)
    pat = a[0]
    res = [disp(f) for f in walk(P(a[1] if len(a) > 1 else "."))
           if fnmatch.fnmatch(f.name, pat) or fnmatch.fnmatch(disp(f), pat)]
    show(res, nlim(o, 100), "files") if res else print(f"no files match {pat}")
    return 0 if res else 1


@tool("stat", "files", "stat PATH", "size, lines, permissions, owner, times, type, encoding, line endings", "stat src/app.py")
def t_stat(a, o):
    p = P(a[0])
    st = p.lstat()
    print(f"path: {disp(p)}\ntype: {'symlink -> ' + os.readlink(p) if p.is_symlink() else 'folder' if p.is_dir() else 'file'}")
    print(f"size: {st.st_size} bytes ({human(st.st_size)})\nmode: {oct(_stat.S_IMODE(st.st_mode))} ({_stat.filemode(st.st_mode)})")
    print(f"modified: {dt.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S')}")
    if p.is_file():
        b = p.read_bytes()
        if is_binary(b):
            print("content: binary")
        else:
            m = meta(p)
            nl = b"\n"
            nlines = b.count(nl) + (0 if b.endswith(nl) or not b else 1)
            print(f"content: text, {m['enc']}, {'CRLF' if m['crlf'] else 'LF'} line endings, {nlines} lines"
                  + ("" if b.endswith(b"\n") or not b else ", no newline at end"))


@tool("head", "files", "head PATH [--n N]", "first N lines, numbered (default 30)", "head README.md --n 10", vopts=("n",))
def t_head(a, o):
    lines = read(P(a[0], kind="file")).split("\n")
    n = int(o.get("n", 30))
    for i, l in enumerate(lines[:n], 1):
        print(f"{i:>5}  {l}")
    if len(lines) > n:
        print(f"... {len(lines) - n} more lines")


@tool("tail", "files", "tail PATH [--n N]", "last N lines, numbered (default 30)", "tail README.md --n 5", vopts=("n",))
def t_tail(a, o):
    lines = read(P(a[0], kind="file")).rstrip("\n").split("\n")
    n = int(o.get("n", 30))
    s = max(0, len(lines) - n)
    for i, l in enumerate(lines[s:], s + 1):
        print(f"{i:>5}  {l}")


@tool("lines", "files", "lines PATH START [END]", "lines START..END with numbers (END default START+40)", "lines src/app.py 1 3")
def t_lines(a, o):
    if len(a) < 2:
        raise Fail("usage: lines PATH START [END]", 2)
    lines = read(P(a[0], kind="file")).split("\n")
    s = max(1, int(a[1]))
    e = min(len(lines), int(a[2]) if len(a) > 2 else s + 40)
    if s > len(lines):
        raise Fail(f"{a[0]} has only {len(lines)} lines")
    for i in range(s, e + 1):
        print(f"{i:>5}  {lines[i - 1]}")


@tool("wc", "files", "wc PATH...", "lines, words, bytes per file and total", "wc src/app.py README.md")
def t_wc(a, o):
    tl = tw = tb = 0
    for x in a or ["."]:
        for f in walk(P(x)):
            b = f.read_bytes()
            if is_binary(b):
                continue
            t = decode(b)[0]
            l, w = t.count("\n"), len(t.split())
            tl, tw, tb = tl + l, tw + w, tb + len(b)
            print(f"{l:>7} {w:>8} {len(b):>9}  {disp(f)}")
    print(f"{tl:>7} {tw:>8} {tb:>9}  total")


@tool("du", "files", "du [PATH] [--n N]", "biggest folders and files under PATH", "du . --n 5", vopts=("n",))
def t_du(a, o):
    base = P(a[0] if a else ".")
    sizes = {}
    for f in walk(base):
        try:
            s = f.lstat().st_size
        except OSError:
            continue
        sizes[disp(f)] = s
        for par in f.parents:
            if par == base.parent or (base not in par.parents and par != base):
                break
            k = disp(par) + "/"
            sizes[k] = sizes.get(k, 0) + s
    rows = sorted(sizes.items(), key=lambda x: -x[1])
    show([f"{human(s):>8}  {k}" for k, s in rows], int(o.get("n", 20)), "entries")


@tool("newest", "files", "newest [PATH] [--n N]", "most recently changed files", "newest . --n 5", vopts=("n",))
def t_newest(a, o):
    fs = sorted(walk(P(a[0] if a else ".")), key=lambda f: -f.lstat().st_mtime)
    show([f"{dt.datetime.fromtimestamp(f.lstat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')}  {disp(f)}" for f in fs], int(o.get("n", 15)), "files")


@tool("bigfiles", "files", "bigfiles [PATH] [--min SIZE]", "files bigger than SIZE (default 1M; 500K, 2G accepted)", "bigfiles . --min 1K", vopts=("min",))
def t_bigfiles(a, o):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)B?", str(o.get("min", "1M")).upper())
    if not m:
        raise Fail("--min like 500K, 1M, 2G", 2)
    lim = float(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " ")
    fs = sorted(((f.lstat().st_size, f) for f in walk(P(a[0] if a else ".")) if f.lstat().st_size >= lim), key=lambda x: -x[0])
    show([f"{human(s):>8}  {disp(f)}" for s, f in fs], nlim(o, 40), "files") if fs else print("no files that big")


@tool("filetype", "files", "filetype PATH...", "text or binary, encoding, BOM, line endings, shebang, final newline", "filetype src/app.py")
def t_filetype(a, o):
    for x in a:
        p = P(x, kind="file")
        b = p.read_bytes()
        if is_binary(b):
            sig = {b"\x89PNG": "png image", b"\xff\xd8": "jpeg image", b"PK\x03\x04": "zip archive", b"\x1f\x8b": "gzip archive",
                   b"%PDF": "pdf", b"\x7fELF": "linux executable (ELF)", b"SQLite format 3": "sqlite database"}
            kind = next((v for k, v in sig.items() if b.startswith(k)), "binary")
            print(f"{disp(p)}: {kind}, {len(b)} bytes")
            continue
        m = meta(p)
        extra = []
        if b.startswith(b"#!"):
            extra.append("shebang " + b.split(b"\n")[0].decode(errors="replace"))
        if b and not b.endswith(b"\n"):
            extra.append("no newline at end")
        if b"\t" in b:
            extra.append("has tabs")
        print(f"{disp(p)}: text, {m['enc']}, {'CRLF' if m['crlf'] else 'LF'}" + (", " + ", ".join(extra) if extra else ""))


@tool("diff", "files", "diff A B [--context N]", "unified diff of two files (or a file and a folder copy)", "diff src/app.py src/app.py", vopts=("context",))
def t_diff(a, o):
    if len(a) != 2:
        raise Fail("usage: diff A B", 2)
    x, y = P(a[0], kind="file"), P(a[1], kind="file")
    d = list(difflib.unified_diff(read(x).split("\n"), read(y).split("\n"), disp(x), disp(y), n=int(o.get("context", 3)), lineterm=""))
    if not d:
        print("identical")
        return 0
    show(d, nlim(o, 150))
    return 1


@tool("checksum", "files", "checksum PATH... [--algo sha256|md5|sha1]", "file hashes (sha256sum format)", "checksum src/app.py", vopts=("algo",))
def t_checksum(a, o):
    al = o.get("algo", "sha256")
    for x in a or ["."]:
        for f in walk(P(x)):
            print(f"{hashlib.new(al, f.read_bytes()).hexdigest()}  {disp(f)}")


@tool("same", "files", "same A B", "are two files byte-identical? (exit 0 yes, 1 no) and where they first differ", "same README.md README.md")
def t_same(a, o):
    x, y = P(a[0], kind="file"), P(a[1], kind="file")
    bx, by = x.read_bytes(), y.read_bytes()
    if bx == by:
        print("identical")
        return 0
    i = next((i for i, (p, q) in enumerate(zip(bx, by)) if p != q), min(len(bx), len(by)))
    line_no = bx[:i].count(b"\n") + 1
    print(f"different: sizes {len(bx)} and {len(by)}, first difference at byte {i} (line {line_no})")
    return 1


@tool("empty", "files", "empty [PATH]", "empty files and empty folders", "empty .")
def t_empty(a, o):
    base = P(a[0] if a else ".")
    res = [disp(f) for f in walk(base) if f.is_file() and f.stat().st_size == 0]
    for r_, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if not dirs and not files:
            res.append(disp(Path(r_)) + "/")
    show(sorted(res), nlim(o, 100), "entries") if res else print("nothing empty")


@tool("show", "files", "show PATH", "whole text file with line numbers (long files: start and end, plus the command for the middle)", "show src/app.py")
def t_show(a, o):
    p = P(a[0], kind="file")
    lines = read(p).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    n = len(lines)
    cut = nlim(o, 200)
    if n <= cut:
        for i, l in enumerate(lines, 1):
            print(f"{i:>5}  {l}")
        if n == 0:
            print("(empty file)")
        return
    for i in range(1, 121):
        print(f"{i:>5}  {lines[i - 1]}")
    print(f"... lines 121-{n - 40} not shown: sa lines {disp(p)} 121 {min(n - 40, 200)}")
    for i in range(n - 39, n + 1):
        print(f"{i:>5}  {lines[i - 1]}")


# ============================================================ EDIT (backup + undo)
def _need(a, k, usage):
    if len(a) < k:
        raise Fail("usage: " + usage, 2)


@tool("replace", "edit", "replace PATH OLD NEW [--all] [--count N]", "replace exact text; must match exactly once unless --all or --count N", "replace src/app.py 'PORT = 8080' 'PORT = 9090'", writes=(0,), vopts=("count",))
def t_replace(a, o):
    _need(a, 3, "replace PATH OLD NEW [--all]")
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    old, new = a[1].replace("\\n", "\n") if "\n" not in a[1] and "\\n" in a[1] and a[1].replace("\\n", "\n") in old_t else a[1], a[2]
    if "\\n" in new and "\n" not in new and "\\n" not in old_t and old != a[1]:
        new = new.replace("\\n", "\n")
    n = old_t.count(old)
    if n == 0:
        first = old.strip().split("\n")[0].strip()
        best = difflib.get_close_matches(first, [l.strip() for l in old_t.split("\n")], 1, 0.5) if first else []
        raise Fail(f"text not found in {disp(p)}; nothing changed" + (f". Closest line: {best[0]!r}" if best else ""))
    want = int(o["count"]) if "count" in o else None
    if want is not None and n != want:
        raise Fail(f"found {n} times, expected {want}; nothing changed")
    if n > 1 and not o.get("all") and want is None:
        lines = [i + 1 for i, l in enumerate(old_t.split("\n")) if old.split("\n")[0] in l][:10]
        raise Fail(f"found {n} times (lines {', '.join(map(str, lines))}); add surrounding text to make it unique, or use --all; nothing changed")
    new_t = old_t.replace(old, new)
    write(p, new_t, "replace")
    changed(p, old_t, new_t, f"replaced {n} occurrence{'s' if n > 1 else ''}")


@tool("replace-re", "edit", "replace-re PATH REGEX REPLACEMENT [--count N]", "regex replace (Python syntax, \\1 groups, multiline mode); reports how many", "replace-re src/app.py 'PORT = \\d+' 'PORT = 7000'", writes=(0,), vopts=("count",))
def t_replace_re(a, o):
    _need(a, 3, "replace-re PATH REGEX REPLACEMENT")
    p = P(a[0], write=True, kind="file")
    try:
        rx = re.compile(a[1], re.M)
    except re.error as e:
        raise Fail(f"bad regex: {e}", 2)
    old_t = read(p)
    new_t, n = rx.subn(a[2], old_t, count=int(o.get("count", 0)))
    if n == 0:
        raise Fail(f"no match for /{a[1]}/ in {disp(p)}; nothing changed")
    write(p, new_t, "replace-re")
    changed(p, old_t, new_t, f"{n} replacement{'s' if n > 1 else ''}")


@tool("insert", "edit", "insert PATH LINE TEXT", "insert TEXT before line LINE (1 = top, end = after the last line); \\n makes new lines", "insert src/app.py 1 '# app'", writes=(0,))
def t_insert(a, o):
    _need(a, 3, "insert PATH LINE TEXT")
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = old_t.split("\n")
    trail = lines and lines[-1] == ""
    if trail:
        lines.pop()
    at = len(lines) + 1 if a[1] in ("end", "$", "-1") else int(a[1])
    if not 1 <= at <= len(lines) + 1:
        raise Fail(f"line {at} is outside 1..{len(lines) + 1}")
    new_lines = a[2].replace("\\n", "\n").split("\n")
    lines[at - 1:at - 1] = new_lines
    new_t = "\n".join(lines) + ("\n" if trail or not old_t else "")
    write(p, new_t, "insert")
    changed(p, old_t, new_t, f"inserted {len(new_lines)} line(s) at line {at}")


@tool("delete-lines", "edit", "delete-lines PATH START [END]", "delete lines START..END (inclusive)", "delete-lines src/app.py 3", writes=(0,))
def t_delete_lines(a, o):
    _need(a, 2, "delete-lines PATH START [END]")
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = old_t.split("\n")
    s, e = int(a[1]), int(a[2]) if len(a) > 2 else int(a[1])
    real = len(lines) - (1 if lines and lines[-1] == "" else 0)
    if not (1 <= s <= e <= real):
        raise Fail(f"range {s}-{e} is outside 1..{real}")
    del lines[s - 1:e]
    new_t = "\n".join(lines)
    write(p, new_t, "delete-lines")
    changed(p, old_t, new_t, f"deleted lines {s}-{e}")


@tool("set-line", "edit", "set-line PATH N TEXT", "replace line N with TEXT", "set-line src/app.py 4 'PORT = 8081'", writes=(0,))
def t_set_line(a, o):
    _need(a, 3, "set-line PATH N TEXT")
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = old_t.split("\n")
    n = int(a[1])
    real = len(lines) - (1 if lines and lines[-1] == "" else 0)
    if not 1 <= n <= real:
        raise Fail(f"line {n} is outside 1..{real}")
    lines[n - 1] = a[2]
    new_t = "\n".join(lines)
    write(p, new_t, "set-line")
    changed(p, old_t, new_t, f"line {n} set")


@tool("append", "edit", "append PATH TEXT", "add TEXT as new line(s) at the end (creates the file if missing)", "append notes.txt 'checked'", writes=(0,))
def t_append(a, o):
    _need(a, 2, "append PATH TEXT")
    p = P(a[0], write=True, must_exist=False, kind="file")
    old_t = read(p) if p.exists() else ""
    add = a[1].replace("\\n", "\n")
    new_t = old_t + ("" if not old_t or old_t.endswith("\n") else "\n") + add + ("" if add.endswith("\n") else "\n")
    write(p, new_t, "append")
    changed(p, old_t, new_t, "appended")


@tool("prepend", "edit", "prepend PATH TEXT", "add TEXT as new line(s) at the top (after a #! line if there is one)", "prepend src/app.py '# header'", writes=(0,))
def t_prepend(a, o):
    _need(a, 2, "prepend PATH TEXT")
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    add = a[1].replace("\\n", "\n").rstrip("\n") + "\n"
    new_t = (old_t.split("\n", 1)[0] + "\n" + add + (old_t.split("\n", 1)[1] if "\n" in old_t else "")) if old_t.startswith("#!") else add + old_t
    write(p, new_t, "prepend")
    changed(p, old_t, new_t, "prepended")


@tool("create", "edit", "create PATH TEXT [--force]", "new file with TEXT (\\n = new line); refuses to overwrite unless --force", "create notes/todo.txt 'first line'", writes=(0,))
def t_create(a, o):
    _need(a, 2, "create PATH TEXT")
    p = P(a[0], write=True, must_exist=False)
    if p.exists() and not o.get("force"):
        raise Fail(f"{disp(p)} already exists; use --force to overwrite (it is backed up)")
    if p.exists() and p.is_dir():
        raise Fail(f"{disp(p)} is a folder")
    old_t = read(p) if p.exists() else ""
    t = a[1].replace("\\n", "\n") if "\n" not in a[1] else a[1]
    if t and not t.endswith("\n"):
        t += "\n"
    write(p, t, "create")
    changed(p, old_t, t, "created" if not old_t else "overwritten")


@tool("copy", "edit", "copy SRC DST [--force]", "copy a file or folder inside the workspace (no overwrite unless --force)", "copy src/app.py src/app_v2.py", writes=(1,))
def t_copy(a, o):
    _need(a, 2, "copy SRC DST")
    s, d = P(a[0]), P(a[1], write=True, must_exist=False)
    if d.is_dir() and s.is_file():
        d = d / s.name
    if d.exists() and not o.get("force"):
        raise Fail(f"{disp(d)} already exists; use --force")
    if s.is_dir():
        if d.exists():
            raise Fail(f"{disp(d)} exists; copy a folder to a new name")
        journal(d, "copy")
        shutil.copytree(s, d, symlinks=True)
    else:
        journal(d, "copy")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    print(f"ok: copied {disp(s)} -> {disp(d)} (undo with: sa undo)")


@tool("move", "edit", "move SRC DST [--force]", "move or rename inside the workspace (no overwrite unless --force)", "move notes.txt docs/notes.txt", writes=(0, 1))
def t_move(a, o):
    _need(a, 2, "move SRC DST")
    s, d = P(a[0], write=True), P(a[1], write=True, must_exist=False)
    if d.is_dir():
        d = d / s.name
    if d.exists() and not o.get("force"):
        raise Fail(f"{disp(d)} already exists; use --force")
    sa = sa_dir()
    jf = sa / "journal.jsonl"
    n = sum(1 for _ in open(jf)) if jf.exists() else 0
    with open(jf, "a") as f:
        e = {"n": n + 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "move", "path": disp(d), "moved_from": disp(s)}
        top = _first_missing(d.parent)
        if top:
            e["mkdirs"] = disp(top)
        f.write(json.dumps(e) + "\n")
    d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists():                                   # --force: the old target goes to the trash, not away
        (sa / "trash").mkdir(exist_ok=True)
        shutil.move(str(d), str(sa / "trash" / f"{n + 1:05d}_{d.name}"))
    os.replace(s, d)
    print(f"ok: moved {disp(s)} -> {disp(d)} (undo with: sa undo)")


@tool("rm", "edit", "rm PATH...", "remove files or folders SAFELY: they go to .sa/trash and `sa undo` brings them back", "rm notes.txt", writes=(0,))
def t_rm(a, o):
    _need(a, 1, "rm PATH...")
    sa = sa_dir()
    (sa / "trash").mkdir(exist_ok=True)
    for x in a:
        p = P(x, write=True)
        if p == root():
            raise Fail("refusing to remove the whole workspace")
        jf = sa / "journal.jsonl"
        n = sum(1 for _ in open(jf)) if jf.exists() else 0
        dest = sa / "trash" / f"{n + 1:05d}_{p.name}"
        with open(jf, "a") as f:
            f.write(json.dumps({"n": n + 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "rm", "path": disp(p), "trash": str(dest.relative_to(root()))}) + "\n")
        shutil.move(str(p), str(dest))
        print(f"ok: {disp(p)} moved to trash (undo with: sa undo)")


@tool("mkdir", "edit", "mkdir PATH...", "make folders (with parents); fine if they exist", "mkdir build/out", writes=(0,))
def t_mkdir(a, o):
    for x in a:
        p = P(x, write=True, must_exist=False)
        if p.exists() and not p.is_dir():
            raise Fail(f"{disp(p)} exists and is a file")
        p.mkdir(parents=True, exist_ok=True)
        print(f"ok: {disp(p)}/")


@tool("chmod", "edit", "chmod PATH MODE", "set permissions: +x, -x, or octal like 644/755/600 (world-writable modes are refused)", "chmod run.sh +x", writes=(0,))
def t_chmod(a, o):
    _need(a, 2, "chmod PATH MODE")
    p = P(a[0], write=True)
    cur = _stat.S_IMODE(p.stat().st_mode)
    m = a[1]
    if m == "+x":
        new = cur | ((cur & 0o444) >> 2)
    elif m == "-x":
        new = cur & ~0o111
    elif re.fullmatch(r"[0-7]{3,4}", m):
        new = int(m, 8)
    else:
        raise Fail("MODE must be +x, -x or octal like 644", 2)
    if new & 0o002:
        raise Fail(f"refusing {oct(new)}: world-writable files are a security hole; use 664 or 775 for a group")
    if new & 0o4000 or new & 0o2000:
        raise Fail("refusing setuid/setgid bits")
    os.chmod(p, new)
    print(f"ok: {disp(p)} {oct(cur)} -> {oct(new)}")


@tool("patch", "edit", "patch PATCHFILE [--dry-run]", "apply a unified diff (from git diff or diff -u); checks it applies cleanly first", "patch fix.diff --dry-run", writes=())
def t_patch(a, o):
    _need(a, 1, "patch PATCHFILE")
    pf = P(a[0], kind="file")
    targets = sorted(set(re.findall(r"^\+\+\+ (?:b/)?(\S+)", read(pf), re.M)) - {"/dev/null"})
    for t in targets:
        P(t, write=True, must_exist=False)
    if shutil.which("git"):
        c, out, err = run(["git", "apply", "--check", "--verbose", str(pf)])
        if c != 0:
            raise Fail("the patch does not apply cleanly; nothing changed:\n" + (err or out).strip()[:1200])
        if o.get("dry_run"):
            print(f"ok: applies cleanly to {', '.join(targets)} (dry run, nothing changed)")
            return
        for t in targets:
            journal(root() / t, "patch")
        c, out, err = run(["git", "apply", str(pf)])
    else:
        need("patch")
        c, out, err = run(["patch", "-p1", "--dry-run", "-i", str(pf)])
        if c != 0:
            raise Fail("the patch does not apply cleanly; nothing changed:\n" + (out + err).strip()[:1200])
        if o.get("dry_run"):
            print("ok: applies cleanly (dry run)")
            return
        for t in targets:
            journal(root() / t, "patch")
        c, out, err = run(["patch", "-p1", "-i", str(pf)])
    if c != 0:
        raise Fail((err or out).strip()[:800])
    print(f"ok: patched {', '.join(targets)} (undo with: sa undo, once per file)")


@tool("eol", "edit", "eol PATH --to lf|crlf", "convert line endings (LF for Linux, CRLF for Windows files)", "eol src/app.py --to lf", writes=(0,), vopts=("to",))
def t_eol(a, o):
    p = P(a[0], write=True, kind="file")
    to = o.get("to", "lf").lower()
    if to not in ("lf", "crlf"):
        raise Fail("--to lf or --to crlf", 2)
    b = p.read_bytes()
    nb = b.replace(b"\r\n", b"\n")
    if to == "crlf":
        nb = nb.replace(b"\n", b"\r\n")
    if nb == b:
        print(f"ok: {disp(p)} already {to.upper()}")
        return
    journal(p, "eol")
    tmp = p.parent / f".{p.name}.sa_tmp"
    tmp.write_bytes(nb)
    os.chmod(tmp, _stat.S_IMODE(p.stat().st_mode))
    os.replace(tmp, p)
    print(f"ok: {disp(p)} now {to.upper()} (undo with: sa undo)")


@tool("tidy", "edit", "tidy PATH [--tabs N]", "remove trailing spaces, end with exactly one newline; --tabs N turns leading tabs into N spaces", "tidy src/app.py", writes=(0,), vopts=("tabs",))
def t_tidy(a, o):
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = [l.rstrip() for l in old_t.split("\n")]
    if "tabs" in o:
        n = int(o["tabs"])
        lines = [re.sub(r"^\t+", lambda m: " " * n * len(m.group(0)), l) for l in lines]
    new_t = "\n".join(lines).rstrip("\n") + "\n" if old_t.strip() else old_t
    if new_t == old_t:
        print(f"ok: {disp(p)} already tidy")
        return
    write(p, new_t, "tidy")
    changed(p, old_t, new_t, "tidied")


@tool("sort-lines", "edit", "sort-lines PATH [--unique] [--reverse] [--numeric]", "sort the lines of a file in place (stable, locale-free)", "sort-lines names.txt --unique", writes=(0,))
def t_sort_lines(a, o):
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = [l for l in old_t.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    if o.get("unique"):
        lines = list(dict.fromkeys(lines))
    key = (lambda s: (float(re.match(r"\s*-?\d+(\.\d+)?", s).group(0)) if re.match(r"\s*-?\d+(\.\d+)?", s) else float("inf"), s)) if o.get("numeric") else None
    lines = sorted(lines, key=key, reverse=bool(o.get("reverse")))
    new_t = "\n".join(lines) + "\n"
    write(p, new_t, "sort-lines")
    changed(p, old_t, new_t, f"sorted {len(lines)} lines")


@tool("dedupe-lines", "edit", "dedupe-lines PATH", "remove repeated lines, keep the first of each, keep the order", "dedupe-lines names.txt", writes=(0,))
def t_dedupe(a, o):
    p = P(a[0], write=True, kind="file")
    old_t = read(p)
    lines = old_t.split("\n")
    end = lines and lines[-1] == ""
    if end:
        lines.pop()
    new = list(dict.fromkeys(lines))
    new_t = "\n".join(new) + ("\n" if end else "")
    if new_t == old_t:
        print(f"ok: no repeated lines in {disp(p)}")
        return
    write(p, new_t, "dedupe-lines")
    changed(p, old_t, new_t, f"removed {len(lines) - len(new)} repeated lines")


@tool("undo", "edit", "undo [--all]", "revert the last change made with sa (or all of them, newest first)", "undo")
def t_undo(a, o):
    jf = root() / ".sa" / "journal.jsonl"
    es = [json.loads(l) for l in open(jf)] if jf.exists() else []
    todo = [e for e in es if not e.get("undone")]
    if not todo:
        print("nothing to undo")
        return 1
    for e in reversed(todo if o.get("all") else todo[-1:]):
        p = root() / e["path"]
        if e["tool"] == "rm":
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root() / e["trash"]), str(p))
            msg = "restored from trash"
        elif e["tool"] == "move":
            os.replace(p, root() / e["moved_from"])
            _remove_made_dirs(e)
            msg = f"moved back to {e['moved_from']}"
        elif e.get("created"):
            (root() / ".sa" / "trash").mkdir(exist_ok=True)
            if p.exists():
                shutil.move(str(p), str(root() / ".sa" / "trash" / f"undo_{e['n']:05d}_{p.name}"))
            _remove_made_dirs(e)
            msg = "removed (it did not exist before; kept in .sa/trash)"
        elif e.get("backup"):
            shutil.copy2(root() / e["backup"], p)
            msg = "restored"
        else:
            msg = "nothing to restore"
        e["undone"] = True
        print(f"ok: {e['path']}: {msg} (undid #{e['n']} {e['tool']})")
    tmp = jf.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e) + "\n" for e in es))
    os.replace(tmp, jf)


@tool("history", "edit", "history", "changes made with sa in this workspace (newest last)", "history")
def t_history(a, o):
    jf = root() / ".sa" / "journal.jsonl"
    es = [json.loads(l) for l in open(jf)] if jf.exists() else []
    if not es:
        print("no changes made with sa yet")
        return
    show([f"#{e['n']} {e['time']} {e['tool']:<12} {e['path']}{'  (undone)' if e.get('undone') else ''}" for e in es], nlim(o, 50), "changes")


# ============================================================ SEARCH
LANG_DEF = {
    ".py": [r"^\s*(?:async\s+)?def\s+{n}\b", r"^\s*class\s+{n}\b", r"^\s*{n}\s*(?::[^=]*)?=(?!=)"],
    ".js": [r"\bfunction\s*\*?\s*{n}\b", r"\b(?:const|let|var)\s+{n}\s*=", r"^\s*(?:async\s+)?{n}\s*\([^)]*\)\s*\{{", r"\bclass\s+{n}\b", r"^\s*{n}\s*:\s*(?:async\s+)?function"],
    ".sh": [r"^\s*(?:function\s+)?{n}\s*\(\s*\)", r"^\s*function\s+{n}\b", r"^\s*(?:export\s+)?{n}="],
    ".go": [r"^func\s+(?:\([^)]*\)\s*)?{n}\b", r"^\s*(?:type|var|const)\s+{n}\b"],
    ".rb": [r"^\s*def\s+(?:self\.)?{n}\b", r"^\s*(?:class|module)\s+{n}\b"],
    "Makefile": [r"^{n}\s*:(?!=)"], ".mk": [r"^{n}\s*:(?!=)"],
    ".yml": [r"^\s*{n}\s*:"], ".yaml": [r"^\s*{n}\s*:"], ".toml": [r"^\s*\[?{n}\]?\s*[=\]]"], ".ini": [r"^\s*\[?{n}\]?\s*[=\]]"],
    ".env": [r"^\s*(?:export\s+)?{n}\s*="], ".sql": [r"(?i)\bcreate\s+(?:table|view|function|index)\s+(?:if\s+not\s+exists\s+)?{n}\b"],
}
for _e in (".ts", ".tsx", ".jsx", ".mjs", ".cjs"):
    LANG_DEF[_e] = LANG_DEF[".js"]
LANG_DEF[".bash"] = LANG_DEF[".sh"]


def _lang(f: Path):
    return LANG_DEF.get(f.name) or LANG_DEF.get(f.suffix) or ([] if f.suffix else (LANG_DEF[".sh"] if f.name.startswith("run") else []))


@tool("grep", "search", "grep PATTERN [PATH] [--context N] [--i] [--files] [--glob '*.py'] [--fixed]", "regex search with line numbers; --fixed for plain text, --i ignore case, --files only file names", "grep 'PORT' src --context 1", vopts=("context", "glob"))
def t_grep(a, o):
    _need(a, 1, "grep PATTERN [PATH]")
    pat = a[0]
    fl = re.I if o.get("i") else 0
    try:
        rx = re.compile(re.escape(pat) if o.get("fixed") else pat, fl)
    except re.error:
        rx = re.compile(re.escape(pat), fl)
    ctx = int(o.get("context", 0))
    out, files, total = [], [], 0
    for f, t in text_files(P(a[1] if len(a) > 1 else "."), o.get("glob")):
        lines = t.split("\n")
        hit = [i for i, l in enumerate(lines) if rx.search(l)]
        if not hit:
            continue
        files.append(disp(f))
        total += len(hit)
        if o.get("files"):
            continue
        shown = set()
        for i in hit:
            for j in range(max(0, i - ctx), min(len(lines), i + ctx + 1)):
                if j not in shown:
                    shown.add(j)
                    out.append(f"{disp(f)}:{j + 1}{':' if j == i or j in hit else '-'} {lines[j][:200]}")
            if ctx:
                out.append("--")
    if not files:
        print(f"no matches for {pat!r}")
        return 1
    if o.get("files"):
        show(files, nlim(o, 100), "files")
    else:
        show(out, nlim(o), "lines")
    print(f"({total} matching lines in {len(files)} files)")


@tool("defs", "search", "defs NAME [PATH]", "where NAME is defined: functions, classes, variables, shell functions, Makefile targets, yaml/ini/env keys, SQL tables", "defs add")
def t_defs(a, o):
    _need(a, 1, "defs NAME [PATH]")
    n = re.escape(a[0])
    res = []
    for f, t in text_files(P(a[1] if len(a) > 1 else ".")):
        pats = [re.compile(p.format(n=n)) for p in _lang(f)]
        for i, l in enumerate(t.split("\n"), 1):
            if any(p.search(l) for p in pats):
                res.append(f"{disp(f)}:{i}: {l.strip()[:160]}")
    show(res, nlim(o, 40), "definitions") if res else print(f"no definition of {a[0]!r} found (try: sa grep {a[0]})")
    return 0 if res else 1


@tool("refs", "search", "refs NAME [PATH]", "every use of NAME as a whole word (definitions marked with *)", "refs add")
def t_refs(a, o):
    _need(a, 1, "refs NAME [PATH]")
    w = re.compile(r"(?<![\w$])" + re.escape(a[0]) + r"(?![\w$])")
    res = []
    for f, t in text_files(P(a[1] if len(a) > 1 else ".")):
        pats = [re.compile(p.format(n=re.escape(a[0]))) for p in _lang(f)]
        for i, l in enumerate(t.split("\n"), 1):
            if w.search(l):
                res.append(f"{'*' if any(p.search(l) for p in pats) else ' '} {disp(f)}:{i}: {l.strip()[:160]}")
    show(res, nlim(o), "uses") if res else print(f"{a[0]!r} is not used anywhere")
    print(f"({len(res)} uses)") if res else None
    return 0 if res else 1


@tool("todo", "search", "todo [PATH]", "TODO, FIXME, XXX, HACK, BUG notes", "todo")
def t_todo(a, o):
    rx = re.compile(r"\b(TODO|FIXME|XXX|HACK|BUG)\b[:\s]*(.*)")
    res = [f"{disp(f)}:{i}: {m.group(1)} {m.group(2).strip()[:140]}" for f, t in text_files(P(a[0] if a else "."))
           for i, l in enumerate(t.split("\n"), 1) for m in [rx.search(l)] if m]
    show(res, nlim(o)) if res else print("no TODO/FIXME notes")


@tool("outline", "search", "outline PATH", "structure of a file: classes/functions (py, js, ts, go, sh), headings (md), targets (Makefile), sections (ini/toml), top keys (yaml/json)", "outline src/app.py")
def t_outline(a, o):
    p = P(a[0], kind="file")
    t = read(p)
    res = []
    if p.suffix == ".py":
        try:
            tree = ast.parse(t)
        except SyntaxError as e:
            raise Fail(f"syntax error at line {e.lineno}: {e.msg}")
        def rec(nodes, ind):
            for nd in nodes:
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = ", ".join(x.arg for x in nd.args.args)
                    res.append(f"{nd.lineno:>5}  {'  ' * ind}def {nd.name}({args})  [{nd.lineno}-{nd.end_lineno}]")
                    rec(nd.body, ind + 1)
                elif isinstance(nd, ast.ClassDef):
                    res.append(f"{nd.lineno:>5}  {'  ' * ind}class {nd.name}  [{nd.lineno}-{nd.end_lineno}]")
                    rec(nd.body, ind + 1)
                elif ind == 0 and isinstance(nd, ast.Assign) and all(isinstance(x, ast.Name) for x in nd.targets):
                    res.append(f"{nd.lineno:>5}  {', '.join(x.id for x in nd.targets)} = ...")
        rec(tree.body, 0)
    elif p.suffix in (".md", ".markdown"):
        res = [f"{i:>5}  {l}" for i, l in enumerate(t.split("\n"), 1) if re.match(r"#{1,6}\s", l)]
    elif p.suffix in (".json",):
        try:
            d = json.loads(t)
        except json.JSONDecodeError as e:
            raise Fail(f"invalid JSON at line {e.lineno} col {e.colno}: {e.msg}")
        res = [f"{k}: {type(v).__name__}" + (f" ({len(v)})" if isinstance(v, (list, dict)) else f" = {json.dumps(v)[:60]}") for k, v in d.items()] if isinstance(d, dict) else [f"list of {len(d)}"]
    elif p.suffix in (".ini", ".toml", ".cfg", ".conf", ".service", ".timer", ".socket"):
        res = [f"{i:>5}  {l.strip()}" for i, l in enumerate(t.split("\n"), 1) if re.match(r"\s*\[[^\]]+\]", l)]
    elif p.suffix in (".yml", ".yaml"):
        res = [f"{i:>5}  {l.rstrip()}" for i, l in enumerate(t.split("\n"), 1) if re.match(r"^ {0,2}[\w.-]+\s*:", l)]
    else:
        pats = [re.compile(x.format(n=r"[\w$]+")) for x in _lang(p)] or [re.compile(x.format(n=r"[\w$]+")) for x in LANG_DEF[".js"] + LANG_DEF[".sh"]]
        res = [f"{i:>5}  {l.strip()[:120]}" for i, l in enumerate(t.split("\n"), 1) if any(x.search(l) for x in pats)]
    show(res, nlim(o, 100)) if res else print("(no structure found)")


@tool("func", "search", "func PATH NAME", "print one function or class with line numbers (python exact; js/sh/go by braces)", "func src/app.py add")
def t_func(a, o):
    _need(a, 2, "func PATH NAME")
    p = P(a[0], kind="file")
    t = read(p)
    lines = t.split("\n")
    if p.suffix == ".py":
        try:
            tree = ast.parse(t)
        except SyntaxError as e:
            raise Fail(f"syntax error at line {e.lineno}: {e.msg}")
        want = a[1].split(".")
        nodes, found = tree.body, None
        for part in want:
            found = next((nd for nd in nodes if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and nd.name == part), None)
            if not found:
                break
            nodes = found.body
        if not found:
            raise Fail(f"no function or class {a[1]!r} in {disp(p)} (sa outline {disp(p)} lists them)")
        s = (found.decorator_list[0].lineno if found.decorator_list else found.lineno)
        e = found.end_lineno
    else:
        pats = [re.compile(x.format(n=re.escape(a[1]))) for x in (_lang(p) or LANG_DEF[".js"])]
        s = next((i + 1 for i, l in enumerate(lines) if any(x.search(l) for x in pats)), None)
        if s is None:
            raise Fail(f"{a[1]!r} not found in {disp(p)}")
        depth, e, opened = 0, s, False
        for i in range(s - 1, len(lines)):
            depth += lines[i].count("{") - lines[i].count("}")
            opened = opened or "{" in lines[i]
            e = i + 1
            if opened and depth <= 0:
                break
            if not opened and i > s + 1:
                break
    for i in range(s, e + 1):
        print(f"{i:>5}  {lines[i - 1]}")


@tool("dup-files", "search", "dup-files [PATH]", "files with identical content (by size, then sha256); deletes nothing", "dup-files .")
def t_dup(a, o):
    by = {}
    for f in walk(P(a[0] if a else ".")):
        if f.is_file() and not f.is_symlink() and f.stat().st_size > 0:
            by.setdefault(f.stat().st_size, []).append(f)
    groups = []
    for s, fs in by.items():
        if len(fs) > 1:
            h = {}
            for f in fs:
                h.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), []).append(disp(f))
            groups += [(s, g) for g in h.values() if len(g) > 1]
    if not groups:
        print("no duplicate files")
        return
    for s, g in sorted(groups, key=lambda x: -x[0])[:nlim(o, 30)]:
        print(f"{human(s)}: " + "  ==  ".join(g))


@tool("count", "search", "count PATTERN [PATH] [--i]", "how many lines match, per file (regex)", "count 'import' src")
def t_count(a, o):
    _need(a, 1, "count PATTERN [PATH]")
    try:
        rx = re.compile(a[0], re.I if o.get("i") else 0)
    except re.error:
        rx = re.compile(re.escape(a[0]))
    res = [(sum(1 for l in t.split("\n") if rx.search(l)), disp(f)) for f, t in text_files(P(a[1] if len(a) > 1 else "."))]
    res = sorted([r for r in res if r[0]], key=lambda x: (-x[0], x[1]))
    show([f"{n:>6}  {f}" for n, f in res], nlim(o, 40), "files")
    print(f"{sum(n for n, _ in res):>6}  total")


# ============================================================ DATA
def _jload(p):
    try:
        return json.loads(read(p))
    except json.JSONDecodeError as e:
        raise Fail(f"{disp(p)}: invalid JSON at line {e.lineno} col {e.colno}: {e.msg}")


def _jdump(p, d, tool_name):
    old = read(p)
    ind = 2
    m = re.search(r"\n( +|\t)\S", old)
    if m:
        ind = "\t" if m.group(1) == "\t" else len(m.group(1))
    new = json.dumps(d, ensure_ascii=False, indent=ind) + ("\n" if old.endswith("\n") or not old else "")
    write(p, new, tool_name)
    return old, new


@tool("json-get", "data", "json-get FILE [KEYPATH]", "value at a key path: a.b[0].c (quote keys with dots: a.\"x.y\")", "json-get config.json db.port")
def t_json_get(a, o):
    d = _jload(P(a[0], kind="file"))
    if len(a) > 1 and a[1] not in (".", ""):
        par, k = dig(d, keypath(a[1]))
        d = par[k]
    print(J(d))


@tool("json-set", "data", "json-set FILE KEYPATH VALUE [--string]", "set a value (VALUE is parsed as JSON: 8080, true, null, [1], {\"a\":1}; --string keeps it text); creates missing keys", "json-set config.json db.port 5433", writes=(0,))
def t_json_set(a, o):
    _need(a, 3, "json-set FILE KEYPATH VALUE")
    p = P(a[0], write=True, kind="file")
    d = _jload(p)
    par, k = dig(d, keypath(a[1]), create=True)
    before = par.get(k, "(missing)") if isinstance(par, dict) else par[k]
    par[k] = a[2] if o.get("string") else parse_value(a[2])
    old, new = _jdump(p, d, "json-set")
    print(f"ok: {disp(p)}: {a[1]}: {J(before) if not isinstance(before, str) or before != '(missing)' else before} -> {J(par[k])} (undo with: sa undo)")


@tool("json-del", "data", "json-del FILE KEYPATH", "remove a key or list item", "json-del config.json debug", writes=(0,))
def t_json_del(a, o):
    _need(a, 2, "json-del FILE KEYPATH")
    p = P(a[0], write=True, kind="file")
    d = _jload(p)
    par, k = dig(d, keypath(a[1]))
    v = par[k]
    del par[k]
    _jdump(p, d, "json-del")
    print(f"ok: {disp(p)}: removed {a[1]} (was {J(v)[:80]}) (undo with: sa undo)")


@tool("json-check", "data", "json-check FILE...", "is it valid JSON? exact line and column of the first error, and a likely cause", "json-check config.json")
def t_json_check(a, o):
    bad = 0
    for x in a:
        for f in walk(P(x), pattern="*.json") if P(x).is_dir() else [P(x)]:
            t = read(f)
            try:
                json.loads(t)
                print(f"ok: {disp(f)}")
            except json.JSONDecodeError as e:
                bad += 1
                line = t.split("\n")[e.lineno - 1] if e.lineno - 1 < len(t.split("\n")) else ""
                hint = ""
                if re.search(r",\s*[}\]]", t):
                    hint = " (a comma before } or ] is not allowed in JSON)"
                elif "'" in line and '"' not in line:
                    hint = " (JSON needs double quotes)"
                elif re.search(r"//|/\*", t):
                    hint = " (JSON has no comments)"
                print(f"error: {disp(f)}:{e.lineno}:{e.colno}: {e.msg}{hint}\n    {line.strip()[:120]}")
    return 1 if bad else 0


@tool("json-fmt", "data", "json-fmt FILE [--indent N] [--sort]", "re-format JSON (keeps values exactly; --sort sorts keys)", "json-fmt config.json", writes=(0,), vopts=("indent",))
def t_json_fmt(a, o):
    p = P(a[0], write=True, kind="file")
    d = _jload(p)
    old = read(p)
    new = json.dumps(d, ensure_ascii=False, indent=int(o.get("indent", 2)), sort_keys=bool(o.get("sort"))) + "\n"
    if new == old:
        print(f"ok: {disp(p)} already formatted")
        return
    write(p, new, "json-fmt")
    print(f"ok: {disp(p)} formatted (undo with: sa undo)")


@tool("json-keys", "data", "json-keys FILE [KEYPATH]", "all key paths with types (flattened), to know what to get or set", "json-keys config.json")
def t_json_keys(a, o):
    d = _jload(P(a[0], kind="file"))
    if len(a) > 1:
        par, k = dig(d, keypath(a[1]))
        d = par[k]
    out = []
    def rec(x, pre):
        if isinstance(x, dict) and x:
            for k, v in x.items():
                kk = f'"{k}"' if "." in str(k) else str(k)
                rec(v, f"{pre}.{kk}" if pre else kk)
        elif isinstance(x, list) and x:
            for i, v in enumerate(x[:20]):
                rec(v, f"{pre}[{i}]")
            if len(x) > 20:
                out.append(f"{pre}[20..{len(x) - 1}] ...")
        else:
            out.append(f"{pre or '.'} = {json.dumps(x, ensure_ascii=False)[:60]}")
    rec(d, "")
    show(out, nlim(o, 120), "keys")


@tool("jsonl-check", "data", "jsonl-check FILE", "every line of a .jsonl file is valid JSON? (lists bad lines)", "jsonl-check events.jsonl")
def t_jsonl(a, o):
    bad, n = [], 0
    for i, l in enumerate(read(P(a[0], kind="file")).split("\n"), 1):
        if not l.strip():
            continue
        n += 1
        try:
            json.loads(l)
        except json.JSONDecodeError as e:
            bad.append(f"{i}: {e.msg} at col {e.colno}: {l[:80]}")
    print(f"{n} records, {len(bad)} invalid")
    show(bad, 30)
    return 1 if bad else 0


def _yaml():
    try:
        import yaml
        return yaml
    except ImportError:
        return None


@tool("yaml-check", "data", "yaml-check FILE...", "valid YAML? (full parse with PyYAML when installed; else tab, indent and duplicate-key checks)", "yaml-check compose.yml")
def t_yaml_check(a, o):
    y = _yaml()
    bad = 0
    for x in a:
        p = P(x, kind="file")
        t = read(p)
        errs = []
        for i, l in enumerate(t.split("\n"), 1):
            if re.match(r"^\s*\t", l):
                errs.append(f"{i}: tab used for indentation (YAML needs spaces)")
        if y:
            try:
                list(y.safe_load_all(t))
            except y.YAMLError as e:
                mk = getattr(e, "problem_mark", None)
                errs.append(f"{mk.line + 1 if mk else '?'}: {getattr(e, 'problem', None) or e}")
        else:
            stack = {}
            for i, l in enumerate(t.split("\n"), 1):
                m = re.match(r"^( *)([\w.-]+)\s*:", l)
                if m:
                    ind = len(m.group(1))
                    stack = {k: v for k, v in stack.items() if k <= ind}
                    seen = stack.setdefault(ind, set()) if ind in stack else stack.setdefault(ind, set())
                    if m.group(2) in seen:
                        errs.append(f"{i}: duplicate key {m.group(2)!r}")
                    seen.add(m.group(2))
                    stack = {k: v for k, v in stack.items() if k <= ind}
                    stack[ind] = seen
        if errs:
            bad += 1
            print(f"error: {disp(p)}")
            show(["  line " + e for e in errs], 20)
        else:
            print(f"ok: {disp(p)}" + ("" if y else " (basic check only: PyYAML is not installed)"))
    return 1 if bad else 0


@tool("yaml-get", "data", "yaml-get FILE KEYPATH", "value at a key path in YAML (needs PyYAML; otherwise use sa grep)", "yaml-get compose.yml services.web.ports")
def t_yaml_get(a, o):
    y = _yaml()
    if not y:
        raise Fail("PyYAML is not installed here; use: sa grep '<key>:' FILE --context 3")
    try:
        d = y.safe_load(read(P(a[0], kind="file")))
    except y.YAMLError as e:
        raise Fail(f"invalid YAML: {e}")
    if len(a) > 1:
        par, k = dig(d, keypath(a[1]))
        d = par[k]
    print(J(d))


def _toml(p):
    try:
        import tomllib
    except ImportError:
        raise Fail("this Python has no tomllib (needs 3.11+); use sa grep")
    try:
        return tomllib.loads(read(p))
    except tomllib.TOMLDecodeError as e:
        raise Fail(f"{disp(p)}: invalid TOML: {e}")


@tool("toml-get", "data", "toml-get FILE [KEYPATH]", "value at a key path in TOML (pyproject.toml, Cargo.toml ...)", "toml-get pyproject.toml project.version")
def t_toml_get(a, o):
    d = _toml(P(a[0], kind="file"))
    if len(a) > 1:
        par, k = dig(d, keypath(a[1]))
        d = par[k]
    print(J(d) if not isinstance(d, (dt.date, dt.datetime)) else d.isoformat())


@tool("toml-check", "data", "toml-check FILE", "valid TOML?", "toml-check pyproject.toml")
def t_toml_check(a, o):
    for x in a:
        _toml(P(x, kind="file"))
        print(f"ok: {disp(P(x))}")


def _ini_find(lines, sec, key):
    cur, si, ki = None, None, None
    for i, l in enumerate(lines):
        m = re.match(r"^\s*\[([^\]]+)\]\s*$", l)
        if m:
            if cur == sec and si is not None:
                return si, ki, i
            cur = m.group(1).strip()
            if cur == sec:
                si = i
            continue
        if cur == sec or (sec == "" and cur is None):
            m = re.match(r"^\s*([^=:#;\s][^=:]*?)\s*[=:]", l)
            if m and m.group(1).strip() == key:
                ki = i
                if sec == "":
                    si = -1
    return si, ki, len(lines)


def _seckey(s):
    if "." not in s:
        return "", s
    sec, key = s.rsplit(".", 1)
    return sec, key


@tool("ini-get", "data", "ini-get FILE [SECTION.]KEY", "value from an ini/cfg/conf/.properties file (no section: top of file)", "ini-get app.ini server.port")
def t_ini_get(a, o):
    _need(a, 2, "ini-get FILE SECTION.KEY")
    lines = read(P(a[0], kind="file")).split("\n")
    sec, key = _seckey(a[1])
    si, ki, _ = _ini_find(lines, sec, key)
    if ki is None:
        raise Fail(f"{a[1]} not found" + ("" if si is not None or sec == "" else f" (no section [{sec}])"))
    print(re.split(r"[=:]", lines[ki], maxsplit=1)[1].strip())


@tool("ini-set", "data", "ini-set FILE [SECTION.]KEY VALUE", "set a value; keeps comments, order and spacing; adds the key or section if missing", "ini-set app.ini server.port 8081", writes=(0,))
def t_ini_set(a, o):
    _need(a, 3, "ini-set FILE SECTION.KEY VALUE")
    p = P(a[0], write=True, kind="file")
    old = read(p)
    lines = old.split("\n")
    sec, key = _seckey(a[1])
    si, ki, end = _ini_find(lines, sec, key)
    if ki is not None:
        m = re.match(r"^(\s*[^=:]*?\s*)([=:])(\s*)", lines[ki])
        lines[ki] = f"{m.group(1)}{m.group(2)}{m.group(3) if m.group(3) else (' ' if ' = ' in lines[ki] or m.group(1).endswith(' ') else '')}{a[2]}"
    elif si is not None:
        ins = end
        while ins > si + 1 and not lines[ins - 1].strip():
            ins -= 1
        lines.insert(ins, f"{key} = {a[2]}")
    elif sec == "":
        lines.insert(0, f"{key} = {a[2]}")
    else:
        while lines and lines[-1] == "":
            lines.pop()
        lines += ["", f"[{sec}]", f"{key} = {a[2]}", ""]
    new = "\n".join(lines)
    write(p, new, "ini-set")
    changed(p, old, new, f"{a[1]} = {a[2]}")


SECRET_KEY = re.compile(r"(?i)(pass(word)?|secret|token|api[_-]?key|private|credential|auth|cookie|session|dsn|_key$)")


@tool("env-get", "data", "env-get FILE KEY", "value of KEY in a .env file (quotes removed)", "env-get .env PORT")
def t_env_get(a, o):
    _need(a, 2, "env-get FILE KEY")
    for l in read(P(a[0], kind="file")).split("\n"):
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][\w.]*)\s*=\s*(.*)$", l)
        if m and m.group(1) == a[1]:
            v = m.group(2).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            print(v)
            return 0
    raise Fail(f"{a[1]} is not set in {a[0]}")


@tool("env-set", "data", "env-set FILE KEY VALUE", "set KEY=VALUE in a .env file (keeps comments and order; quotes values with spaces)", "env-set .env PORT 8081", writes=(0,))
def t_env_set(a, o):
    _need(a, 3, "env-set FILE KEY VALUE")
    if not re.fullmatch(r"[A-Za-z_][\w.]*", a[1]):
        raise Fail(f"{a[1]!r} is not a valid variable name", 2)
    p = P(a[0], write=True, must_exist=False, kind="file")
    old = read(p) if p.exists() else ""
    v = a[2] if re.fullmatch(r"[\w.,/:@+%=-]*", a[2]) else '"' + a[2].replace("\\", "\\\\").replace('"', '\\"') + '"'
    lines, done = old.split("\n") if old else [], False
    for i, l in enumerate(lines):
        m = re.match(r"^(\s*(?:export\s+)?)([A-Za-z_][\w.]*)\s*=", l)
        if m and m.group(2) == a[1]:
            lines[i] = f"{m.group(1)}{a[1]}={v}"
            done = True
    if not done:
        while lines and lines[-1] == "":
            lines.pop()
        lines.append(f"{a[1]}={v}")
    new = "\n".join(lines) + "\n"
    write(p, new, "env-set")
    shown = "****" if SECRET_KEY.search(a[1]) else v
    print(f"ok: {disp(p)}: {a[1]}={shown} ({'changed' if done else 'added'}) (undo with: sa undo)")


@tool("env-list", "data", "env-list FILE", "variables in a .env file; secret-looking values are masked", "env-list .env")
def t_env_list(a, o):
    rows = []
    for i, l in enumerate(read(P(a[0], kind="file")).split("\n"), 1):
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][\w.]*)\s*=\s*(.*)$", l)
        if m:
            v = m.group(2).strip()
            rows.append(f"{i:>4}  {m.group(1)}={'****' + (f' ({len(v)} chars)' if v else ' (empty)') if SECRET_KEY.search(m.group(1)) else v}")
    show(rows, nlim(o, 100), "variables") if rows else print("no variables")


def _csv(p):
    t = read(p)
    try:
        dialect = csv.Sniffer().sniff(t[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(t), dialect))
    if not rows:
        raise Fail(f"{disp(p)} is empty")
    return rows, getattr(dialect, "delimiter", ",")


@tool("csv-head", "data", "csv-head FILE [--n N]", "first rows as an aligned table (delimiter detected: , ; tab |)", "csv-head data.csv --n 5", vopts=("n",))
def t_csv_head(a, o):
    rows, d = _csv(P(a[0], kind="file"))
    n = int(o.get("n", 10))
    shown = rows[:n + 1]
    w = [min(30, max(len(r[i]) if i < len(r) else 0 for r in shown)) for i in range(max(len(r) for r in shown))]
    for r in shown:
        print("  ".join((r[i] if i < len(r) else "")[:30].ljust(w[i]) for i in range(len(w))).rstrip())
    print(f"({len(rows) - 1} data rows, {len(rows[0])} columns, delimiter {d!r})")


@tool("csv-cols", "data", "csv-cols FILE", "column names with type guess, empty count and an example value", "csv-cols data.csv")
def t_csv_cols(a, o):
    rows, _ = _csv(P(a[0], kind="file"))
    head, data = rows[0], rows[1:]
    for i, h in enumerate(head):
        vals = [r[i] for r in data if i < len(r)]
        nonempty = [v for v in vals if v.strip()]
        kind = "int" if nonempty and all(re.fullmatch(r"-?\d+", v.strip()) for v in nonempty) else \
               "number" if nonempty and all(re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", v.strip()) for v in nonempty) else \
               "date" if nonempty and all(re.match(r"\d{4}-\d{2}-\d{2}", v.strip()) for v in nonempty) else "text"
        print(f"{i + 1:>3}  {h!r:<24} {kind:<7} empty={len(vals) - len(nonempty):<5} e.g. {nonempty[0][:30] if nonempty else ''}")
    bad = [j + 2 for j, r in enumerate(data) if len(r) != len(head)]
    if bad:
        print(f"warning: {len(bad)} rows have a different number of fields (lines {', '.join(map(str, bad[:10]))})")


def _col(head, c):
    if c in head:
        return head.index(c)
    if c.isdigit() and 1 <= int(c) <= len(head):
        return int(c) - 1
    low = [h.strip().lower() for h in head]
    if c.strip().lower() in low:
        return low.index(c.strip().lower())
    raise Fail(f"no column {c!r}; columns: {', '.join(head)}")


def _num(v):
    try:
        return float(v.replace(",", "")) if v.strip() else None
    except ValueError:
        return None


@tool("csv-stats", "data", "csv-stats FILE [COLUMN]", "count, empty, unique, min, max, sum, mean for numbers; top values for text", "csv-stats data.csv amount")
def t_csv_stats(a, o):
    rows, _ = _csv(P(a[0], kind="file"))
    head, data = rows[0], rows[1:]
    cols = [_col(head, a[1])] if len(a) > 1 else range(len(head))
    for i in cols:
        vals = [r[i] for r in data if i < len(r)]
        nums = [x for x in (_num(v) for v in vals) if x is not None]
        line = f"{head[i]}: rows={len(vals)} empty={sum(1 for v in vals if not v.strip())} unique={len(set(vals))}"
        if nums and len(nums) >= 0.8 * len([v for v in vals if v.strip()]):
            line += f" min={min(nums):g} max={max(nums):g} sum={sum(nums):g} mean={sum(nums) / len(nums):.4g}"
        else:
            from collections import Counter
            line += " top=" + ", ".join(f"{k!r}x{v}" for k, v in Counter(vals).most_common(3))
        print(line)


@tool("csv-filter", "data", "csv-filter FILE COLUMN OP VALUE [--out FILE]", "rows where COLUMN OP VALUE (OP: = != > < >= <= contains startswith); prints CSV or writes --out", "csv-filter data.csv amount '>' 10", vopts=("out",))
def t_csv_filter(a, o):
    _need(a, 4, "csv-filter FILE COLUMN OP VALUE")
    rows, d = _csv(P(a[0], kind="file"))
    head, data = rows[0], rows[1:]
    i, op, v = _col(head, a[1]), a[2], a[3]
    def ok(x):
        xn, vn = _num(x), _num(v)
        if op in (">", "<", ">=", "<=") and xn is not None and vn is not None:
            return {">": xn > vn, "<": xn < vn, ">=": xn >= vn, "<=": xn <= vn}[op]
        return {"=": x == v, "==": x == v, "!=": x != v, "contains": v in x, "startswith": x.startswith(v), ">": x > v, "<": x < v, ">=": x >= v, "<=": x <= v}.get(op, None)
    if ok("") is None:
        raise Fail("OP must be one of = != > < >= <= contains startswith", 2)
    res = [r for r in data if i < len(r) and ok(r[i])]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=d, lineterminator="\n")
    w.writerow(head)
    w.writerows(res)
    if o.get("out"):
        p = P(o["out"], write=True, must_exist=False, kind="file")
        old = read(p) if p.exists() else ""
        write(p, buf.getvalue(), "csv-filter")
        print(f"ok: {len(res)} of {len(data)} rows written to {disp(p)} (undo with: sa undo)")
    else:
        show(buf.getvalue().rstrip("\n").split("\n"), nlim(o, 50), "rows")
        print(f"({len(res)} of {len(data)} rows)")


@tool("csv-to-json", "data", "csv-to-json FILE [--out FILE]", "CSV rows as a JSON list of objects (numbers stay text, exactly as in the file)", "csv-to-json data.csv", vopts=("out",))
def t_csv_json(a, o):
    rows, _ = _csv(P(a[0], kind="file"))
    out = json.dumps([dict(zip(rows[0], r)) for r in rows[1:]], ensure_ascii=False, indent=2) + "\n"
    if o.get("out"):
        p = P(o["out"], write=True, must_exist=False, kind="file")
        write(p, out, "csv-to-json")
        print(f"ok: {len(rows) - 1} objects written to {disp(p)} (undo with: sa undo)")
    else:
        show(out.rstrip("\n").split("\n"), nlim(o, 80))


@tool("xml-check", "data", "xml-check FILE...", "well-formed XML? exact line and column of the first error", "xml-check pom.xml")
def t_xml(a, o):
    import xml.etree.ElementTree as ET
    bad = 0
    for x in a:
        p = P(x, kind="file")
        try:
            r = ET.fromstring(read(p).encode())
            print(f"ok: {disp(p)} (root <{r.tag}>, {sum(1 for _ in r.iter())} elements)")
        except ET.ParseError as e:
            bad += 1
            print(f"error: {disp(p)}:{e.position[0]}:{e.position[1]}: {e}")
    return 1 if bad else 0


def _db(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


@tool("sql-tables", "data", "sql-tables DB", "tables and views in a SQLite file, with row counts (read only)", "sql-tables app.db")
def t_sql_tables(a, o):
    p = P(a[0], kind="file")
    with _db(p) as c:
        for name, kind in c.execute("select name, type from sqlite_master where type in ('table','view') and name not like 'sqlite_%' order by name"):
            n = c.execute(f'select count(*) from "{name}"').fetchone()[0]
            print(f"{kind:<5} {name}  ({n} rows)")


@tool("sql-schema", "data", "sql-schema DB [TABLE]", "CREATE statements, columns, indexes, foreign keys (read only)", "sql-schema app.db users")
def t_sql_schema(a, o):
    p = P(a[0], kind="file")
    with _db(p) as c:
        q = "select sql from sqlite_master where sql is not null" + (" and tbl_name = ?" if len(a) > 1 else "") + " order by type desc, name"
        rows = c.execute(q, (a[1],) if len(a) > 1 else ()).fetchall()
        if not rows:
            raise Fail(f"no table {a[1]!r}" if len(a) > 1 else "empty database")
        for (s,) in rows:
            print(s + ";")
        if len(a) > 1:
            for fk in c.execute(f'pragma foreign_key_list("{a[1]}")'):
                print(f"-- foreign key: {fk[3]} -> {fk[2]}.{fk[4]}")


@tool("sql-query", "data", "sql-query DB \"SELECT ...\"", "run a read-only query (the file is opened read only; anything but SELECT/WITH/PRAGMA is refused)", "sql-query app.db \"select count(*) from users\"")
def t_sql_query(a, o):
    _need(a, 2, "sql-query DB QUERY")
    q = a[1].strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with|pragma|explain)\b", q) or ";" in q:
        raise Fail("only one SELECT / WITH / PRAGMA / EXPLAIN query is allowed (the database is opened read only)", 2)
    p = P(a[0], kind="file")
    with _db(p) as c:
        try:
            cur = c.execute(q)
        except sqlite3.Error as e:
            raise Fail(f"sqlite: {e}")
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(nlim(o, 50) + 1)
    print(" | ".join(cols))
    show([" | ".join("NULL" if v is None else str(v) for v in r) for r in rows], nlim(o, 50), "rows")
    print(f"({len(rows) if len(rows) <= nlim(o, 50) else str(nlim(o, 50)) + '+'} rows)")


@tool("sql-check", "data", "sql-check DB", "integrity check and foreign-key violations of a SQLite file (read only)", "sql-check app.db")
def t_sql_check(a, o):
    with _db(P(a[0], kind="file")) as c:
        ic = c.execute("pragma integrity_check").fetchall()
        fk = c.execute("pragma foreign_key_check").fetchall()
    print("integrity: " + ", ".join(r[0] for r in ic))
    if fk:
        print(f"foreign key violations: {len(fk)}")
        show([f"  {r[0]} rowid {r[1]} -> {r[2]} (constraint #{r[3]})" for r in fk], 30)
        return 1
    print("foreign keys: ok")
    return 0 if ic and ic[0][0] == "ok" else 1


# ============================================================ CODE
@tool("py-check", "code", "py-check [PATH]", "compile every Python file: syntax errors with file:line, and undefined-name hints", "py-check src")
def t_py_check(a, o):
    bad = n = 0
    for f in walk(P(a[0] if a else "."), pattern="*.py"):
        n += 1
        try:
            ast.parse(read(f), str(f))
        except SyntaxError as e:
            bad += 1
            print(f"error: {disp(f)}:{e.lineno}:{e.offset}: {e.msg}\n    {(e.text or '').strip()[:120]}")
        except Fail as e:
            print(f"skip: {e}")
    print(f"{n} files, {bad} with syntax errors" if bad else f"ok: {n} Python files compile")
    return 1 if bad else 0


@tool("py-imports", "code", "py-imports PATH", "what a Python file or folder imports, and which of those cannot be found here", "py-imports src")
def t_py_imports(a, o):
    import importlib.util
    mods = {}
    base = P(a[0] if a else ".")
    local = {f.stem for f in walk(root(), pattern="*.py")} | {d.name for d in root().iterdir() if d.is_dir()}
    for f in walk(base, pattern="*.py"):
        try:
            tree = ast.parse(read(f))
        except (SyntaxError, Fail):
            continue
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                for x in nd.names:
                    mods.setdefault(x.name.split(".")[0], set()).add(disp(f))
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.level == 0:
                mods.setdefault(nd.module.split(".")[0], set()).add(disp(f))
    sys.path.insert(0, str(root()))
    for m in sorted(mods):
        where = "local" if m in local else "stdlib" if m in getattr(sys, "stdlib_module_names", ()) else \
                ("installed" if importlib.util.find_spec(m) else "MISSING")
        print(f"{where:<9} {m}  ({', '.join(sorted(mods[m])[:3])}{'...' if len(mods[m]) > 3 else ''})")


@tool("js-check", "code", "js-check PATH...", "syntax check JavaScript files with node --check", "js-check src/index.js")
def t_js_check(a, o):
    need("node")
    bad = 0
    for x in a:
        for f in [P(x)] if P(x).is_file() else [f for f in walk(P(x)) if f.suffix in (".js", ".mjs", ".cjs")]:
            c, out, err = run(["node", "--check", str(f)])
            if c:
                bad += 1
                print(f"error: {disp(f)}\n" + "\n".join("    " + l for l in err.strip().split("\n")[:6]))
            else:
                print(f"ok: {disp(f)}")
    return 1 if bad else 0


@tool("sh-check", "code", "sh-check PATH...", "syntax check shell scripts (bash -n), plus shellcheck warnings when installed", "sh-check run.sh")
def t_sh_check(a, o):
    bad = 0
    for x in a:
        for f in [P(x)] if P(x).is_file() else [f for f in walk(P(x)) if f.suffix in (".sh", ".bash")]:
            c, out, err = run(["bash", "-n", str(f)])
            if c:
                bad += 1
                print(f"error: {disp(f)}: " + err.strip().replace(str(f), disp(f))[:400])
                continue
            msg = f"ok: {disp(f)}"
            if shutil.which("shellcheck"):
                c2, out2, _ = run(["shellcheck", "-f", "gcc", str(f)])
                ws = [l.replace(str(f), disp(f)) for l in out2.strip().split("\n") if l]
                if ws:
                    msg += f" ({len(ws)} shellcheck notes)"
                    print(msg)
                    show(["    " + w for w in ws], 15)
                    continue
            print(msg)
    return 1 if bad else 0


CHECKERS = {".json": "json-check", ".yml": "yaml-check", ".yaml": "yaml-check", ".toml": "toml-check", ".py": "py-check",
            ".sh": "sh-check", ".bash": "sh-check", ".js": "js-check", ".mjs": "js-check", ".xml": "xml-check", ".jsonl": "jsonl-check",
            ".service": "unit-check", ".timer": "unit-check"}


@tool("lint", "code", "lint [PATH]", "check every file whose type is known (json, yaml, toml, python, shell, js, xml, systemd, Dockerfile, compose, crontab)", "lint .")
def t_lint(a, o):
    bad = 0
    targets = [P(a[0])] if a and P(a[0]).is_file() else list(walk(P(a[0] if a else ".")))
    for f in targets:
        name = CHECKERS.get(f.suffix)
        if f.name.startswith("Dockerfile"):
            name = "dockerfile-check"
        elif f.name in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
            name = "compose-check"
        elif f.parent.name in ("cron.d",) or f.name in ("crontab",):
            name = "cron-check"
        if not name or (name == "js-check" and not shutil.which("node")):
            continue
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rc = TOOLS[name]["f"]([disp(f)], {}) or 0
        except Fail as e:
            rc = 1
            print(f"error: {e}")
        finally:
            sys.stdout = old
        out = buf.getvalue().strip()
        if rc:
            bad += 1
            print(out)
        elif o.get("verbose"):
            print(out)
    print(f"{len(targets)} files looked at, {bad} with problems" if bad else f"ok: no problems in {len(targets)} files")
    return 1 if bad else 0


@tool("tests-list", "code", "tests-list [PATH]", "every test (python unittest/pytest, js test()/it(), go Test*) with file:line", "tests-list tests")
def t_tests_list(a, o):
    res = []
    for f, t in text_files(P(a[0] if a else ".")):
        if f.suffix == ".py" and (f.name.startswith("test") or f.name.endswith("_test.py")):
            try:
                tree = ast.parse(t)
            except SyntaxError:
                continue
            for nd in tree.body:
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name.startswith("test"):
                    res.append(f"{disp(f)}:{nd.lineno}: {disp(f).replace('/', '.')[:-3]}.{nd.name}")
                elif isinstance(nd, ast.ClassDef):
                    for m in nd.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test"):
                            res.append(f"{disp(f)}:{m.lineno}: {disp(f).replace('/', '.')[:-3]}.{nd.name}.{m.name}")
        elif f.suffix in (".js", ".ts", ".mjs") and (".test." in f.name or ".spec." in f.name or f.name.startswith("test")):
            for i, l in enumerate(t.split("\n"), 1):
                m = re.search(r"\b(?:it|test)\s*\(\s*['\"`]([^'\"`]+)", l)
                if m:
                    res.append(f"{disp(f)}:{i}: {m.group(1)}")
        elif f.suffix == ".go" and f.name.endswith("_test.go"):
            for i, l in enumerate(t.split("\n"), 1):
                m = re.match(r"func (Test\w+)", l)
                if m:
                    res.append(f"{disp(f)}:{i}: {m.group(1)}")
    show(res, nlim(o, 100), "tests") if res else print("no tests found")
    print(f"({len(res)} tests)") if res else None


@tool("test-one", "code", "test-one ID", "run ONE test. ID = tests.test_m.T.test_add (unittest) or tests/test_m.py::test_add (pytest) or a name to match", "test-one test_add")
def t_test_one(a, o):
    _need(a, 1, "test-one ID")
    tid = a[0]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root())] + ([str(root() / "src")] if (root() / "src").is_dir() else [])))
    has_pytest = subprocess.run([sys.executable, "-c", "import pytest"], capture_output=True).returncode == 0
    if "::" in tid or (has_pytest and "." not in tid):
        argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", tid] if "::" in tid else [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", tid]
        if not has_pytest:
            raise Fail("pytest is not installed; use a unittest id like tests.test_m.TestX.test_y")
    elif "." in tid:
        argv = [sys.executable, "-m", "unittest", "-v", tid]
    else:
        hits = [l.split(": ", 1)[1] for l in _capture(t_tests_list, [], {"all": True}) if l.endswith("." + tid) or l.endswith(" " + tid)]
        if not hits:
            raise Fail(f"no test named {tid!r} (sa tests-list shows them)")
        argv = [sys.executable, "-m", "unittest", "-v", *hits[:20]]
    try:
        r = subprocess.run(argv, cwd=root(), env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise Fail("the test did not finish in 120s")
    out = (r.stdout + r.stderr).strip().split("\n")
    show(out, nlim(o, 80))
    print("result: PASS" if r.returncode == 0 else f"result: FAIL (exit {r.returncode})")
    return 0 if r.returncode == 0 else 1


def _capture(f, a, o):
    buf, old = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        f(a, o)
    except Fail:
        pass
    finally:
        sys.stdout = old
    return [l for l in buf.getvalue().split("\n") if l and not l.startswith("(")]


@tool("deps", "code", "deps", "declared dependencies (requirements*.txt, pyproject, package.json, go.mod, Cargo.toml, Gemfile) and whether Python ones are installed", "deps")
def t_deps(a, o):
    import importlib.util
    found = False
    for f in sorted(root().glob("requirements*.txt")):
        found = True
        print(f"{disp(f)}:")
        for l in read(f).split("\n"):
            l = l.split("#")[0].strip()
            if not l or l.startswith("-"):
                continue
            name = re.split(r"[<>=!~\[; ]", l)[0]
            mod = name.lower().replace("-", "_")
            alias = {"pyyaml": "yaml", "beautifulsoup4": "bs4", "pillow": "PIL", "scikit_learn": "sklearn", "python_dateutil": "dateutil"}
            ok = importlib.util.find_spec(alias.get(mod, mod)) is not None
            print(f"  {'installed' if ok else 'MISSING  '}  {l}")
    pj = root() / "package.json"
    if pj.exists():
        found = True
        d = _jload(pj)
        for sec in ("dependencies", "devDependencies"):
            for k, v in (d.get(sec) or {}).items():
                print(f"  {'installed' if (root() / 'node_modules' / k).exists() else 'missing  '}  {k} {v}  ({sec})")
    for fn in ("pyproject.toml", "go.mod", "Cargo.toml", "Gemfile", "Pipfile"):
        if (root() / fn).exists():
            found = True
            print(f"{fn}: present (read it with sa show {fn})")
    if not found:
        print("no dependency files found")


@tool("make-targets", "code", "make-targets [MAKEFILE]", "Makefile targets with their first command and ## help comments", "make-targets")
def t_make_targets(a, o):
    p = P(a[0] if a else "Makefile", kind="file")
    lines = read(p).split("\n")
    res = []
    for i, l in enumerate(lines):
        m = re.match(r"^([A-Za-z0-9_.%/-]+)\s*:(?![=:])\s*([^#]*)(?:##\s*(.*))?", l)
        if m and not m.group(1).startswith("."):
            cmd = lines[i + 1].strip() if i + 1 < len(lines) and lines[i + 1].startswith("\t") else ""
            res.append(f"{i + 1:>4}  {m.group(1)}" + (f"  (needs: {m.group(2).strip()})" if m.group(2).strip() else "") +
                       (f"  ## {m.group(3).strip()}" if m.group(3) else "") + (f"\n        {cmd[:100]}" if cmd else ""))
    show(res, nlim(o, 60), "targets") if res else print("no targets")


@tool("entrypoints", "code", "entrypoints", "how this project is started, built and tested (scripts, Makefile, Dockerfile, Procfile, __main__, CI)", "entrypoints")
def t_entry(a, o):
    r = root()
    pj = r / "package.json"
    if pj.exists():
        for k, v in (_jload(pj).get("scripts") or {}).items():
            print(f"npm run {k:<14} -> {v}")
    if (r / "Makefile").exists():
        for l in _capture(t_make_targets, [], {})[:15]:
            if not l.startswith(" "):
                print("make " + l.split()[1])
    for f in list(r.glob("Dockerfile*")) + list(r.glob("*/Dockerfile")):
        for l in read(f).split("\n"):
            if re.match(r"\s*(CMD|ENTRYPOINT)\b", l, re.I):
                print(f"{disp(f)}: {l.strip()}")
    if (r / "Procfile").exists():
        print("Procfile: " + read(r / "Procfile").strip().replace("\n", " | "))
    for f in walk(r, 3000, "__main__.py"):
        print(f"python3 -m {disp(f.parent).replace('/', '.')}")
    for f in walk(r, 3000, "*.py"):
        try:
            if "__name__ == \"__main__\"" in read(f) or "__name__ == '__main__'" in read(f):
                print(f"python3 {disp(f)}")
        except Fail:
            pass
    for ci in (".github/workflows", ".gitlab-ci.yml", "Jenkinsfile", ".circleci"):
        if (r / ci).exists():
            print(f"CI: {ci}")


# ============================================================ GIT
@tool("git-status", "git", "git-status", "branch, ahead/behind, staged, changed, untracked, conflicts: one compact block", "git-status")
def t_git_status(a, o):
    out = git("status", "--porcelain=v1", "-b")
    lines = out.rstrip("\n").split("\n")
    print(lines[0].replace("## ", "branch: "))
    groups = {"conflict": [], "staged": [], "changed": [], "untracked": []}
    for l in lines[1:]:
        x, y, f = l[0], l[1], l[3:]
        if l.startswith("??"):
            groups["untracked"].append(f)
        elif "U" in (x, y) or (x, y) in (("A", "A"), ("D", "D")):
            groups["conflict"].append(f)
        else:
            if x not in " ?":
                groups["staged"].append(f"{x} {f}")
            if y not in " ?":
                groups["changed"].append(f"{y} {f}")
    for k, v in groups.items():
        if v:
            print(f"{k} ({len(v)}): " + ", ".join(v[:15]) + (" ..." if len(v) > 15 else ""))
    if not any(groups.values()):
        print("clean: nothing to commit")
    st = git("stash", "list", check=False).strip()
    if st:
        print(f"stashes: {len(st.split(chr(10)))}")


@tool("git-diff", "git", "git-diff [PATH] [--staged] [--stat]", "what changed (capped; --stat for a summary)", "git-diff --stat")
def t_git_diff(a, o):
    args = ["diff", "--no-color"] + (["--staged"] if o.get("staged") else []) + (["--stat"] if o.get("stat") else []) + (["--", a[0]] if a else [])
    out = git(*args).rstrip("\n")
    show(out.split("\n"), nlim(o, 120)) if out else print("no changes" + (" staged" if o.get("staged") else ""))


@tool("git-log", "git", "git-log [PATH] [--n N]", "recent commits: short hash, date, author, subject", "git-log --n 5", vopts=("n",))
def t_git_log(a, o):
    out = git("log", f"-{int(o.get('n', 15))}", "--date=short", "--pretty=format:%h %ad %an: %s", *(["--", a[0]] if a else []), check=False)
    print(out.strip() or "no commits yet")


@tool("git-branches", "git", "git-branches", "local branches with last commit, current marked *, merged into current marked (merged)", "git-branches")
def t_git_branches(a, o):
    merged = set(l.strip("* ").strip() for l in git("branch", "--merged").split("\n") if l.strip())
    out = git("branch", "-vv", "--no-color")
    for l in out.rstrip().split("\n"):
        name = l[2:].split()[0] if l.strip() else ""
        print(l + ("  (merged)" if name in merged and not l.startswith("*") else ""))


@tool("git-show", "git", "git-show REV:PATH | REV", "a file as it was at a commit (REV:PATH), or one commit's summary and diff stat", "git-show HEAD~1:src/app.py")
def t_git_show(a, o):
    _need(a, 1, "git-show REV:PATH")
    if ":" in a[0]:
        out = git("show", a[0])
        show(out.rstrip("\n").split("\n"), nlim(o, 200))
    else:
        print(git("show", "--stat", "--no-color", "--format=%h %ad %an%n%s%n%n%b", "--date=short", a[0]).strip())


@tool("git-blame", "git", "git-blame PATH LINE [END]", "who last changed these lines, in which commit and when", "git-blame src/app.py 4")
def t_git_blame(a, o):
    _need(a, 2, "git-blame PATH LINE [END]")
    e = a[2] if len(a) > 2 else a[1]
    print(git("blame", "-L", f"{a[1]},{e}", "--date=short", "--", a[0]).rstrip())


@tool("git-conflicts", "git", "git-conflicts", "files with merge conflict markers and each conflict's two sides (line numbers)", "git-conflicts")
def t_git_conflicts(a, o):
    files = set(l for l in git("diff", "--name-only", "--diff-filter=U", check=False).split("\n") if l)
    for f, t in text_files(root()):
        if "\n<<<<<<< " in "\n" + t:
            files.add(disp(f))
    if not files:
        print("no conflicts")
        return 0
    for f in sorted(files):
        lines = read(root() / f).split("\n")
        print(f"{f}:")
        i = 0
        while i < len(lines):
            if lines[i].startswith("<<<<<<<"):
                mid = next((j for j in range(i, len(lines)) if lines[j].startswith("=======")), None)
                end = next((j for j in range(i, len(lines)) if lines[j].startswith(">>>>>>>")), None)
                if mid is None or end is None:
                    print(f"  line {i + 1}: unfinished conflict marker")
                    break
                ours = " / ".join(l.strip() for l in lines[i + 1:mid])[:100]
                theirs = " / ".join(l.strip() for l in lines[mid + 1:end])[:100]
                print(f"  lines {i + 1}-{end + 1}: ours [{lines[i][8:].strip()}]: {ours!r}  |  theirs [{lines[end][8:].strip()}]: {theirs!r}")
                i = end
            i += 1
    return 1


@tool("git-untracked", "git", "git-untracked", "files git does not track and does not ignore", "git-untracked")
def t_git_untracked(a, o):
    out = git("ls-files", "--others", "--exclude-standard").strip()
    show(out.split("\n"), nlim(o, 80), "files") if out else print("no untracked files")


@tool("git-stashes", "git", "git-stashes", "stashes with the files each one touches", "git-stashes")
def t_git_stashes(a, o):
    out = git("stash", "list").strip()
    if not out:
        print("no stashes")
        return
    for l in out.split("\n"):
        ref = l.split(":")[0]
        files = git("stash", "show", "--name-only", ref, check=False).strip().replace("\n", ", ")
        print(f"{l}\n    files: {files}")


@tool("git-file-history", "git", "git-file-history PATH [--n N]", "commits that changed a file, including renames", "git-file-history src/app.py", vopts=("n",))
def t_git_fh(a, o):
    _need(a, 1, "git-file-history PATH")
    print(git("log", "--follow", f"-{int(o.get('n', 20))}", "--date=short", "--pretty=format:%h %ad %an: %s", "--", a[0]).strip() or "no history")


@tool("git-restore", "git", "git-restore PATH [--rev REV]", "put a file back as it was at REV (default HEAD); the current version is backed up for sa undo", "git-restore src/app.py", writes=(0,), vopts=("rev",))
def t_git_restore(a, o):
    _need(a, 1, "git-restore PATH")
    p = P(a[0], write=True, must_exist=False)
    rev = o.get("rev", "HEAD")
    need("git")
    c, content, err = run(["git", "show", f"{rev}:{disp(p)}"])
    if c != 0:
        raise Fail(f"{disp(p)} does not exist at {rev}: {err.strip()[:200]}")
    old = read(p) if p.exists() else ""
    write(p, content, "git-restore")
    changed(p, old, content, f"restored from {rev}")


@tool("git-ignored", "git", "git-ignored PATH", "is PATH ignored by git, and by which rule in which file", "git-ignored .env")
def t_git_ignored(a, o):
    _need(a, 1, "git-ignored PATH")
    need("git")
    c, out, _ = run(["git", "check-ignore", "-v", a[0]])
    print(f"ignored: {out.strip()}" if c == 0 else f"not ignored: {a[0]}")
    return 0 if c == 0 else 1


# ============================================================ OPS
@tool("ports", "ops", "ports [PATH]", "port numbers mentioned in config files (compose, env, ini, yaml, json, nginx, systemd, Dockerfile EXPOSE)", "ports .")
def t_ports(a, o):
    rx = re.compile(r"(?i)(?:\bport[s]?\b[\"']?\s*[:=]\s*[\"']?|\bEXPOSE\s+|\blisten\s+(?:[\d.]+:)?|--port[= ]|\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0):|^\s*-\s*[\"']?(?:\d+:)?)(\d{2,5})\b")
    res = []
    for f, t in text_files(P(a[0] if a else ".")):
        if f.suffix in (".py", ".js", ".ts", ".go", ".md") and f.name != "Dockerfile":
            continue
        for i, l in enumerate(t.split("\n"), 1):
            for m in rx.finditer(l):
                if 1 <= int(m.group(1)) <= 65535:
                    res.append(f"{disp(f)}:{i}: {m.group(1)}  ({l.strip()[:80]})")
    show(res, nlim(o, 60)) if res else print("no ports found in config files")


CRON_NAMES = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
              "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
CRON_MACRO = {"@yearly": "0 0 1 1 *", "@annually": "0 0 1 1 *", "@monthly": "0 0 1 * *", "@weekly": "0 0 * * 0", "@daily": "0 0 * * *",
              "@midnight": "0 0 * * *", "@hourly": "0 * * * *"}


def cron_parse(expr):
    expr = CRON_MACRO.get(expr.strip(), expr.strip())
    f = expr.split()
    if len(f) != 5:
        raise Fail(f"a cron schedule has 5 fields (minute hour day month weekday), got {len(f)}: {expr!r}")
    lims = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
    names = ["minute", "hour", "day-of-month", "month", "day-of-week"]
    sets = []
    for fld, (lo, hi), nm in zip(f, lims, names):
        vals = set()
        for part in fld.lower().split(","):
            m = re.fullmatch(r"(\*|[\w]+(?:-[\w]+)?)(?:/(\d+))?", part)
            if not m:
                raise Fail(f"bad {nm} field {fld!r}")
            rng, step = m.group(1), int(m.group(2) or 1)
            if step < 1:
                raise Fail(f"bad step in {fld!r}")
            def num(x):
                v = CRON_NAMES.get(x, None)
                if v is None:
                    if not x.isdigit():
                        raise Fail(f"bad value {x!r} in {nm}")
                    v = int(x)
                if not lo <= v <= hi:
                    raise Fail(f"{nm} value {v} is outside {lo}-{hi}")
                return v
            if rng == "*":
                s, e = lo, hi
            elif "-" in rng:
                s, e = map(num, rng.split("-"))
                if s > e:
                    raise Fail(f"range {rng} goes backwards in {nm}")
            else:
                s = num(rng)
                e = hi if m.group(2) else s
            vals |= set(range(s, e + 1, step))
        if nm == "day-of-week" and 7 in vals:
            vals = (vals - {7}) | {0}
        sets.append(vals)
    return sets, f


def cron_next(expr, start, n):
    (mi, ho, dom, mon, dow), f = cron_parse(expr)
    dom_any, dow_any = f[2] == "*", f[4] == "*"
    t = start.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    out, guard = [], 0
    while len(out) < n and guard < 600000:
        guard += 1
        if t.month not in mon:
            t = (t.replace(day=1, hour=0, minute=0) + dt.timedelta(days=32)).replace(day=1)
            continue
        dm, dw = t.day in dom, (t.weekday() + 1) % 7 in dow
        day_ok = (dm and dw) if (dom_any or dow_any) else (dm or dw)
        if not day_ok:
            t = t.replace(hour=0, minute=0) + dt.timedelta(days=1)
            continue
        if t.hour not in ho:
            t = t.replace(minute=0) + dt.timedelta(hours=1)
            continue
        if t.minute not in mi:
            t += dt.timedelta(minutes=1)
            continue
        out.append(t)
        t += dt.timedelta(minutes=1)
    return out


def _explain_field(vals, lo, hi, unit, names=None):
    v = sorted(vals)
    if len(v) == hi - lo + 1:
        return f"every {unit}"
    if len(v) > 2 and all(b - a == v[1] - v[0] for a, b in zip(v, v[1:])) and v[0] == lo:
        return f"every {v[1] - v[0]} {unit}s"
    lab = [names[x] if names else str(x) for x in v]
    return f"{unit} {', '.join(lab[:12])}{' ...' if len(lab) > 12 else ''}"


@tool("cron-explain", "ops", "cron-explain \"EXPR\" [--from YYYY-MM-DDTHH:MM] [--n N]", "what a cron schedule means in words, and its next run times (UTC unless --from is given)", "cron-explain '*/15 9-17 * * 1-5'", vopts=("from", "n"))
def t_cron_explain(a, o):
    _need(a, 1, "cron-explain \"EXPR\"")
    expr = " ".join(a) if len(a) == 5 else a[0]
    (mi, ho, dom, mon, dow), f = cron_parse(expr)
    days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    mons = [None, "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print(f"schedule: {expr}")
    print(f"  minute:  {_explain_field(mi, 0, 59, 'minute')}\n  hour:    {_explain_field(ho, 0, 23, 'hour')}")
    print(f"  day:     {'any' if f[2] == '*' else _explain_field(dom, 1, 31, 'day')}\n  month:   {_explain_field(mon, 1, 12, 'month', mons)}")
    print(f"  weekday: {'any' if f[4] == '*' else _explain_field(dow, 0, 6, 'weekday', days)}")
    if f[2] != "*" and f[4] != "*":
        print("  note: day-of-month AND day-of-week are both set: cron runs when EITHER matches")
    start = dt.datetime.fromisoformat(o["from"]) if o.get("from") else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    nxt = cron_next(expr, start, int(o.get("n", 3)))
    print("next runs after " + start.strftime("%Y-%m-%d %H:%M") + ": " + ", ".join(t.strftime("%Y-%m-%d %H:%M %a") for t in nxt))


@tool("cron-check", "ops", "cron-check FILE", "check a crontab or /etc/cron.d file: fields, user column, script paths that do not exist, missing final newline", "cron-check etc/cron.d/backup")
def t_cron_check(a, o):
    p = P(a[0], kind="file")
    raw = p.read_bytes()
    t = read(p)
    is_d = "cron.d" in str(p) or p.name not in ("crontab",) and not p.name.endswith(".crontab")
    errs, n = [], 0
    for i, l in enumerate(t.split("\n"), 1):
        s = l.strip()
        if not s or s.startswith("#") or re.match(r"^[A-Za-z_]\w*\s*=", s):
            continue
        n += 1
        parts = s.split()
        k = 1 if s.startswith("@") else 5
        try:
            cron_parse(" ".join(parts[:k]))
        except Fail as e:
            errs.append(f"{i}: {e}")
            continue
        rest = parts[k:]
        if is_d and rest and not re.fullmatch(r"[a-z_][a-z0-9_-]*", rest[0]):
            errs.append(f"{i}: /etc/cron.d lines need a user before the command (got {rest[0]!r})")
        cmd = rest[1:] if is_d and rest else rest
        for tok in cmd:
            if re.match(r"^(\.?/|[\w.-]+/)[\w./-]+\.(sh|py|pl|rb)$", tok):
                q = (root() / tok.lstrip("/")) if not tok.startswith("/") else None
                if q is not None and not q.exists():
                    errs.append(f"{i}: script {tok} does not exist")
        if "%" in s and "\\%" not in s:
            errs.append(f"{i}: '%' means newline in cron; write \\% (e.g. date +\\%F)")
    if raw and not raw.endswith(b"\n"):
        errs.append("file does not end with a newline: cron ignores the last line")
    if errs:
        print(f"error: {disp(p)}")
        show(["  line " + e if e[0].isdigit() else "  " + e for e in errs], 30)
        return 1
    print(f"ok: {disp(p)} ({n} jobs)")


@tool("unit-check", "ops", "unit-check FILE", "check a systemd unit: sections, ExecStart absolute path, Restart/Type values, WantedBy, typos in keys", "unit-check app.service")
def t_unit_check(a, o):
    p = P(a[0], kind="file")
    t = read(p)
    known = {"Unit": {"Description", "After", "Before", "Requires", "Wants", "BindsTo", "PartOf", "Conflicts", "Documentation", "ConditionPathExists", "StartLimitIntervalSec", "StartLimitBurst"},
             "Service": {"Type", "ExecStart", "ExecStartPre", "ExecStartPost", "ExecStop", "ExecReload", "Restart", "RestartSec", "User", "Group", "WorkingDirectory",
                         "Environment", "EnvironmentFile", "PIDFile", "TimeoutStartSec", "TimeoutStopSec", "KillMode", "LimitNOFILE", "StandardOutput", "StandardError",
                         "SyslogIdentifier", "UMask", "Nice", "PrivateTmp", "ProtectSystem", "ProtectHome", "NoNewPrivileges", "RemainAfterExit", "SuccessExitStatus"},
             "Install": {"WantedBy", "RequiredBy", "Alias", "Also"}, "Timer": {"OnCalendar", "OnBootSec", "OnUnitActiveSec", "Persistent", "Unit", "AccuracySec", "RandomizedDelaySec"},
             "Socket": {"ListenStream", "ListenDatagram", "Accept"}}
    errs, sec, seen = [], None, {}
    for i, l in enumerate(t.split("\n"), 1):
        s = l.strip()
        if not s or s[0] in "#;":
            continue
        m = re.fullmatch(r"\[(\w+)\]", s)
        if m:
            sec = m.group(1)
            seen[sec] = {}
            if sec not in known:
                errs.append(f"{i}: unknown section [{sec}]")
            continue
        if "=" not in s:
            errs.append(f"{i}: not key=value: {s[:60]}")
            continue
        k, v = [x.strip() for x in s.split("=", 1)]
        if sec is None:
            errs.append(f"{i}: {k} is outside any [Section]")
            continue
        seen[sec][k] = (i, v)
        if sec in known and k not in known[sec]:
            near = difflib.get_close_matches(k, sorted(known[sec]), 1, 0.7)
            errs.append(f"{i}: unknown key {k} in [{sec}]" + (f" (did you mean {near[0]}?)" if near else ""))
        if k.startswith("Exec") and v and not re.match(r"^[@\-:+!]*/", v):
            errs.append(f"{i}: {k} must start with an absolute path (got {v.split()[0]!r})")
        if k == "Restart" and v not in ("no", "always", "on-success", "on-failure", "on-abnormal", "on-abort", "on-watchdog"):
            errs.append(f"{i}: Restart={v} is not valid")
        if k == "Type" and v not in ("simple", "exec", "forking", "oneshot", "dbus", "notify", "idle"):
            errs.append(f"{i}: Type={v} is not valid")
    if p.suffix == ".service" and "ExecStart" not in seen.get("Service", {}) and seen.get("Service", {}).get("Type", (0, ""))[1] != "oneshot":
        errs.append("[Service] has no ExecStart")
    if p.suffix == ".service" and "Install" not in seen:
        errs.append("no [Install] section: `systemctl enable` will not work (add WantedBy=multi-user.target)")
    if errs:
        print(f"error: {disp(p)}")
        show(["  " + ("line " if e[0].isdigit() else "") + e for e in errs], 30)
        return 1
    print(f"ok: {disp(p)}")


@tool("compose-check", "ops", "compose-check FILE", "docker compose file: YAML, services have image or build, port format, host port clashes, volumes declared, depends_on targets exist, healthchecks", "compose-check docker-compose.yml")
def t_compose_check(a, o):
    p = P(a[0], kind="file")
    y = _yaml()
    if not y:
        print("note: PyYAML not installed: only text checks")
        return t_yaml_check([a[0]], o)
    try:
        d = y.safe_load(read(p)) or {}
    except y.YAMLError as e:
        raise Fail(f"invalid YAML: {e}")
    svcs = d.get("services") or {}
    errs, warns, hostports = [], [], {}
    if not svcs:
        errs.append("no services")
    for name, s in svcs.items():
        s = s or {}
        if "image" not in s and "build" not in s:
            errs.append(f"{name}: needs image: or build:")
        for pt in s.get("ports") or []:
            ps = str(pt.get("published", "")) if isinstance(pt, dict) else str(pt)
            m = re.fullmatch(r"(?:[\d.]+:)?(\d+)(?:-\d+)?(?::(\d+)(?:-\d+)?)?(?:/(?:tcp|udp))?", ps)
            if not m and not isinstance(pt, dict):
                errs.append(f"{name}: bad port {pt!r} (HOST:CONTAINER, e.g. \"8080:80\")")
            elif m and m.group(2):
                hp = m.group(1)
                if hp in hostports:
                    errs.append(f"{name}: host port {hp} is also used by {hostports[hp]}")
                hostports[hp] = name
        dep = s.get("depends_on") or []
        for x in (dep if isinstance(dep, list) else list(dep)):
            if x not in svcs:
                errs.append(f"{name}: depends_on {x!r} which is not a service")
        for v in s.get("volumes") or []:
            src = (v.get("source") if isinstance(v, dict) else str(v).split(":")[0]) or ""
            if src and not src.startswith((".", "/", "~", "$")) and src not in (d.get("volumes") or {}):
                errs.append(f"{name}: named volume {src!r} is not declared under top-level volumes:")
        if "healthcheck" not in s:
            warns.append(f"{name}: no healthcheck")
        for k in s:
            if k not in {"image", "build", "ports", "volumes", "environment", "env_file", "depends_on", "command", "entrypoint", "restart", "healthcheck",
                         "networks", "container_name", "working_dir", "user", "labels", "expose", "deploy", "logging", "profiles", "secrets", "configs",
                         "extra_hosts", "cap_add", "cap_drop", "privileged", "tty", "stdin_open", "init", "ulimits", "platform", "pull_policy", "hostname",
                         "network_mode", "shm_size", "stop_grace_period", "tmpfs", "devices", "dns", "links", "sysctls", "read_only", "mem_limit", "cpus"}:
                near = difflib.get_close_matches(k, ["ports", "volumes", "environment", "depends_on", "healthcheck", "restart", "command", "image", "build"], 1, 0.7)
                errs.append(f"{name}: unknown key {k!r}" + (f" (did you mean {near[0]}?)" if near else ""))
    for e in errs:
        print(f"error: {e}")
    for w in warns:
        print(f"note: {w}")
    print(f"{'ok' if not errs else str(len(errs)) + ' problems'}: {disp(p)} ({len(svcs)} services)")
    return 1 if errs else 0


@tool("dockerfile-check", "ops", "dockerfile-check FILE", "Dockerfile: FROM first, :latest, apt without -y or cleanup, ADD vs COPY, CMD form, missing USER, COPY sources that do not exist", "dockerfile-check Dockerfile")
def t_dockerfile(a, o):
    p = P(a[0] if a else "Dockerfile", kind="file")
    lines = read(p).replace("\\\n", " ").split("\n")
    errs, notes, first, has_user = [], [], None, False
    for i, l in enumerate(lines, 1):
        s = l.strip()
        if not s or s.startswith("#"):
            continue
        ins = s.split()[0].upper()
        if first is None:
            first = ins
            if ins not in ("FROM", "ARG"):
                errs.append(f"{i}: the first instruction must be FROM (got {ins})")
        if ins not in {"FROM", "RUN", "CMD", "LABEL", "EXPOSE", "ENV", "ADD", "COPY", "ENTRYPOINT", "VOLUME", "USER", "WORKDIR", "ARG", "ONBUILD", "STOPSIGNAL", "HEALTHCHECK", "SHELL", "MAINTAINER"}:
            errs.append(f"{i}: unknown instruction {ins}")
        if ins == "FROM" and (s.endswith(":latest") or (":" not in s.split()[1] and "@" not in s.split()[1] and s.split()[1] != "scratch")):
            notes.append(f"{i}: base image without a fixed tag ({s.split()[1]}): builds can change")
        if ins == "RUN" and re.search(r"apt-get install(?![^&|;]*\s-y)", s):
            errs.append(f"{i}: apt-get install without -y will wait for input and fail")
        if ins == "RUN" and "apt-get install" in s and "rm -rf /var/lib/apt/lists" not in s:
            notes.append(f"{i}: apt lists not cleaned in the same RUN (bigger image)")
        if ins == "ADD" and not re.search(r"https?://|\.tar", s):
            notes.append(f"{i}: use COPY instead of ADD for local files")
        if ins in ("CMD", "ENTRYPOINT") and not s[len(ins):].strip().startswith("["):
            notes.append(f"{i}: {ins} in shell form: signals do not reach the program (use the [\"exec\", \"form\"])")
        if ins == "USER":
            has_user = True
        if ins == "COPY" and "--from" not in s:
            srcs = s.split()[1:-1]
            for x in srcs:
                if not x.startswith("--") and not any(c in x for c in "*?$") and not (p.parent / x).exists():
                    errs.append(f"{i}: COPY source {x} does not exist next to the Dockerfile")
    if not has_user:
        notes.append("no USER: the container runs as root")
    for e in errs:
        print(f"error: line {e}")
    for n in notes:
        print(f"note: {'line ' if n[0].isdigit() else ''}{n}")
    print(f"{'ok' if not errs else str(len(errs)) + ' problems'}: {disp(p)}")
    return 1 if errs else 0


LEVEL = re.compile(r"\b(FATAL|CRITICAL|CRIT|ERROR|ERR|WARN(?:ING)?|INFO|DEBUG|TRACE|NOTICE|ALERT|EMERG)\b", re.I)
TS = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?|\b\d{2}:\d{2}:\d{2}\b|\[\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}[^\]]*\])")


def _norm_msg(s):
    s = TS.sub("<time>", s)
    s = re.sub(r"\b[0-9a-f]{8,}\b", "<id>", s, flags=re.I)
    s = re.sub(r"\b\d+(\.\d+)?\b", "<n>", s)
    return re.sub(r"\s+", " ", s).strip()


@tool("log-errors", "ops", "log-errors FILE [--top N] [--level ERROR]", "error lines grouped by message (numbers, ids and times ignored), with counts and first/last line", "log-errors app.log", vopts=("top", "level"))
def t_log_errors(a, o):
    p = P(a[0], kind="file")
    want = o.get("level", "")
    rx = re.compile(r"\b(" + re.escape(want) + r")\b", re.I) if want else re.compile(r"\b(FATAL|CRITICAL|CRIT|ERROR|ERR|EXCEPTION|Traceback|panic|failed|failure)\b", re.I)
    groups = {}
    for i, l in enumerate(read(p).split("\n"), 1):
        if rx.search(l):
            k = _norm_msg(l)[:160]
            g = groups.setdefault(k, [0, i, i, l.strip()])
            g[0] += 1
            g[2] = i
    if not groups:
        print("no error lines")
        return
    top = sorted(groups.items(), key=lambda x: (-x[1][0], x[1][1]))[: int(o.get("top", 15))]
    for k, (n, f1, fl, ex) in top:
        print(f"{n:>5}x  lines {f1}-{fl}: {ex[:170]}")
    print(f"({sum(g[0] for g in groups.values())} error lines, {len(groups)} different messages)")


@tool("log-levels", "ops", "log-levels FILE", "how many lines per level (ERROR, WARN, INFO ...), and the time span of the log", "log-levels app.log")
def t_log_levels(a, o):
    from collections import Counter
    t = read(P(a[0], kind="file")).split("\n")
    c = Counter(m.group(1).upper().replace("WARNING", "WARN") for l in t for m in [LEVEL.search(l)] if m)
    ts = [m.group(1) for l in t for m in [TS.search(l)] if m]
    for k, v in c.most_common():
        print(f"{k:<9}{v:>8}")
    print(f"{len(t)} lines" + (f"; first time {ts[0]}, last time {ts[-1]}" if ts else ""))


@tool("log-window", "ops", "log-window FILE FROM TO", "lines between two times (any format that sorts as text, e.g. 2026-12-14T10:00 or 10:05:00)", "log-window app.log 10:00 10:10")
def t_log_window(a, o):
    _need(a, 3, "log-window FILE FROM TO")
    res, inside = [], False
    for i, l in enumerate(read(P(a[0], kind="file")).split("\n"), 1):
        m = TS.search(l)
        if m:
            ts = m.group(1).strip("[]").replace("T", " ")
            fr, to = a[1].replace("T", " "), a[2].replace("T", " ")
            cmpts = ts[-len(fr):] if len(fr) <= 8 and ":" in fr and len(ts) > 8 else ts
            cmpts = ts.split(" ")[1][:len(fr)] if len(fr) <= 8 and " " in ts else ts[:max(len(fr), len(to))]
            inside = fr <= cmpts <= to
        if inside:
            res.append(f"{i}: {l[:200]}")
    show(res, nlim(o, 80)) if res else print("no lines in that window")


@tool("disk", "ops", "disk", "free space of the filesystem holding the workspace, and the workspace size", "disk")
def t_disk(a, o):
    u = shutil.disk_usage(root())
    size = sum(f.lstat().st_size for f in walk(root()))
    print(f"filesystem: {human(u.total)} total, {human(u.used)} used, {human(u.free)} free ({u.used * 100 // u.total}% used)")
    print(f"workspace: {human(size)}")


@tool("procs", "ops", "procs [FILTER]", "running processes (pid, cpu, memory, command), optionally filtered by text", "procs python")
def t_procs(a, o):
    rows = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            rss = int(re.search(r"VmRSS:\s+(\d+)", (d / "status").read_text()).group(1)) if "VmRSS" in (d / "status").read_text() else 0
        except Exception:
            continue
        if not cmd or (a and a[0].lower() not in cmd.lower()):
            continue
        rows.append((int(d.name), rss, cmd))
    show([f"{pid:>7}  {human(rss * 1024):>7}  {cmd[:120]}" for pid, rss, cmd in sorted(rows, key=lambda r: -r[1])], nlim(o, 30), "processes") if rows else print("no matching processes")


@tool("env-tools", "ops", "env-tools", "which common tools exist here and their versions (git, python3, node, docker, make, gcc, go, java ...)", "env-tools")
def t_env_tools(a, o):
    for exe, flag in [("python3", "--version"), ("pip3", "--version"), ("git", "--version"), ("node", "--version"), ("npm", "--version"), ("make", "--version"),
                      ("gcc", "--version"), ("go", "version"), ("java", "-version"), ("docker", "--version"), ("kubectl", "version --client"), ("curl", "--version"),
                      ("jq", "--version"), ("rg", "--version"), ("sqlite3", "--version"), ("openssl", "version"), ("shellcheck", "--version"), ("systemctl", "--version"), ("crontab", "-V")]:
        w = shutil.which(exe)
        if not w:
            print(f"{exe:<11} missing")
            continue
        try:
            r = subprocess.run([exe, *flag.split()], capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL)
            v = (r.stdout or r.stderr).strip().split("\n")[0][:70]
        except Exception:
            v = "(present)"
        print(f"{exe:<11} {v}")
    print(f"network: {'probably offline' if not os.environ.get('SA_NET') else os.environ['SA_NET']} (no network calls are made by sa)")


@tool("cert-info", "ops", "cert-info FILE", "subject, issuer, valid from/until and days left of a PEM certificate (needs openssl)", "cert-info certs/site.crt")
def t_cert(a, o):
    p = P(a[0], kind="file")
    need("openssl")
    c, out, err = run(["openssl", "x509", "-in", str(p), "-noout", "-subject", "-issuer", "-startdate", "-enddate"])
    if c:
        raise Fail("not a PEM certificate: " + err.strip()[:200])
    print(out.strip())
    m = re.search(r"notAfter=(.+)", out)
    if m:
        end = dt.datetime.strptime(m.group(1).strip().replace(" GMT", ""), "%b %d %H:%M:%S %Y")
        days = (end - dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)).days
        print(f"days left: {days}" + ("  EXPIRED" if days < 0 else "  (expires within 30 days)" if days < 30 else ""))


@tool("url", "ops", "url URL", "split a URL or DSN into scheme, user, host, port, path, query (passwords masked)", "url 'postgres://app:pw@db:5432/main?sslmode=require'")
def t_url(a, o):
    _need(a, 1, "url URL")
    u = urllib.parse.urlsplit(a[0])
    print(f"scheme: {u.scheme}\nuser: {u.username or ''}\npassword: {'****' if u.password else ''}\nhost: {u.hostname or ''}")
    try:
        port = u.port
    except ValueError:
        port = "INVALID"
    print(f"port: {port or ''}\npath: {u.path}\nquery: {dict(urllib.parse.parse_qsl(u.query))}\nfragment: {u.fragment}")


# ============================================================ SAFETY
SECRET_RX = [("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
             ("AWS key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")), ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
             ("Slack token", re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}")), ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
             ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")), ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
             ("password in URL", re.compile(r"\b\w+://[^/\s:@]+:[^@\s/]{3,}@")),
             ("assigned secret", re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token|auth[_-]?key)\b\s*[:=]\s*[\"']?(?!\$\{?|<|changeme|example|xxx|\*\*\*)[^\s\"']{6,}"))]


@tool("secrets", "safety", "secrets [PATH]", "find keys, tokens and passwords in files (values masked); exit 1 if any", "secrets .")
def t_secrets(a, o):
    res = []
    for f, t in text_files(P(a[0] if a else ".")):
        if f.name.endswith((".example", ".sample", ".template")):
            continue
        for i, l in enumerate(t.split("\n"), 1):
            for name, rx in SECRET_RX:
                m = rx.search(l)
                if m:
                    v = m.group(0)
                    res.append(f"{disp(f)}:{i}: {name}: {v[:4]}{'*' * min(12, max(0, len(v) - 4))}")
                    break
    show(res, nlim(o, 50), "findings") if res else print("no secrets found")
    return 1 if res else 0


@tool("perms", "safety", "perms [PATH]", "risky permissions: world-writable, setuid, private keys readable by others, scripts without +x, executables without #!", "perms .")
def t_perms(a, o):
    res = []
    for f in walk(P(a[0] if a else ".")):
        try:
            m = _stat.S_IMODE(f.lstat().st_mode)
        except OSError:
            continue
        if f.is_symlink():
            continue
        if m & 0o002:
            res.append(f"world-writable {oct(m)}: {disp(f)}")
        if m & 0o6000:
            res.append(f"setuid/setgid {oct(m)}: {disp(f)}")
        if (f.suffix in (".pem", ".key") or f.name.startswith("id_")) and m & 0o077:
            res.append(f"private key readable by others {oct(m)}: {disp(f)} (use 600)")
        head = f.read_bytes()[:2] if f.stat().st_size else b""
        if f.suffix in (".sh", ".bash") and not m & 0o100:
            res.append(f"script not executable {oct(m)}: {disp(f)} (sa chmod {disp(f)} +x)")
        if m & 0o100 and f.suffix in (".sh", ".py", ".pl", ".rb", "") and head != b"#!" and not is_binary(f.read_bytes()[:512]) and f.stat().st_size:
            res.append(f"executable without #! line: {disp(f)}")
    show(res, nlim(o, 50), "findings") if res else print("ok: no risky permissions")
    return 1 if res else 0


RISKY = [(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b.*(\s/(\s|$)|\s/\*|\s~|\$HOME|\s\.\.?(/\*)?(\s|$)|\s\$\{?\w+\}?/?\*?(\s|$))", "recursive delete of a broad or variable path"),
         (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\b.*\s(/[^\s]*|[^\s]*\*)", "recursive delete of an absolute path or a wildcard"),
         (r"\bmkfs\b|\bdd\b.*\bof=/dev/", "formats or overwrites a disk"), (r"chmod\s+(-R\s+)?777", "world-writable permissions"),
         (r"\b(curl|wget)\b[^|]*\|\s*(ba|z)?sh\b", "downloads and runs a script"), (r"(?i)\bdrop\s+(database|table|schema)\b", "drops a database or table"),
         (r"(?i)\btruncate\s+(table\s+)?\w+", "empties a table"), (r"(?i)\bdelete\s+from\s+\w+\s*(;|$)", "deletes every row (no WHERE)"),
         (r"\bgit\s+(push\s+.*(--force|-f)\b|reset\s+--hard|clean\s+-[a-z]*f)", "rewrites or discards git history/files"),
         (r">\s*/dev/sd|>\s*/etc/", "overwrites a system file"), (r"\bkill(all)?\s+-9\s+(-1|1)\b", "kills every process"),
         (r"\bfind\b.*-delete\b", "deletes everything find matches"), (r":\(\)\s*\{\s*:\|:&\s*\};:", "fork bomb"),
         (r"\b(shutdown|reboot|halt|poweroff)\b", "stops the machine"), (r"--no-verify\b", "skips git hooks/checks"),
         (r"\bsudo\b", "runs as root"), (r"\b(iptables\s+-F|ufw\s+disable)\b", "removes the firewall")]


@tool("risky", "safety", "risky FILE...", "read a script, Makefile, SQL file, hook or CI file and list lines that destroy data or weaken security (it is NOT run)", "risky deploy.sh")
def t_risky(a, o):
    res = []
    for x in a:
        for f, t in text_files(P(x)):
            for i, l in enumerate(t.split("\n"), 1):
                s = l.strip()
                if not s or s.startswith(("#", "//", "--")):
                    continue
                for rx, why in RISKY:
                    if re.search(rx, s):
                        res.append(f"{disp(f)}:{i}: {why}: {s[:120]}")
                        break
    show(res, nlim(o, 50), "findings") if res else print("ok: nothing destructive found")
    return 1 if res else 0


@tool("backup", "safety", "backup PATH", "snapshot a file or folder into .sa/snapshots/<time>/ (restore with sa copy)", "backup src")
def t_backup(a, o):
    p = P(a[0])
    d = sa_dir() / "snapshots" / time.strftime("%Y%m%d-%H%M%S")
    dest = d / disp(p) if p != root() else d / "workspace"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if p.is_dir():
        shutil.copytree(p, dest, symlinks=True, ignore=shutil.ignore_patterns(".sa", ".git", "node_modules"))
    else:
        shutil.copy2(p, dest)
    print(f"ok: {disp(p)} saved to {disp(dest)}")


@tool("verify", "safety", "verify SUMSFILE", "check files against a checksum list (sha256sum/md5sum format): OK, FAILED, MISSING", "verify SHA256SUMS")
def t_verify(a, o):
    p = P(a[0], kind="file")
    bad = n = 0
    for l in read(p).split("\n"):
        m = re.match(r"^([0-9a-fA-F]{32,128})\s+\*?(.+)$", l.strip())
        if not m:
            continue
        n += 1
        h, name = m.group(1).lower(), m.group(2)
        al = {32: "md5", 40: "sha1", 64: "sha256", 128: "sha512"}.get(len(h), "sha256")
        try:
            f = P(str(p.parent / name) if not os.path.isabs(name) else name)
        except Fail:
            print(f"MISSING  {name}")
            bad += 1
            continue
        ok = hashlib.new(al, f.read_bytes()).hexdigest() == h
        bad += not ok
        print(f"{'OK     ' if ok else 'FAILED '}  {name}")
    print(f"{n} checked, {bad} problems")
    return 1 if bad or not n else 0


# ============================================================ TEXT
@tool("b64", "text", "b64 enc|dec TEXT", "base64 encode or decode (decode shows text, or the byte count if binary)", "b64 enc hello")
def t_b64(a, o):
    _need(a, 2, "b64 enc|dec TEXT")
    if a[0].startswith("enc"):
        print(base64.b64encode(a[1].encode()).decode())
    else:
        s = a[1].strip()
        try:
            b = base64.b64decode(s + "=" * (-len(s) % 4), altchars=b"-_" if "-" in s or "_" in s else None, validate=False)
        except Exception as e:
            raise Fail(f"not base64: {e}")
        print(b.decode() if not is_binary(b) else f"(binary, {len(b)} bytes)")


@tool("hash", "text", "hash TEXT [--algo sha256]", "hash of a string (sha256 default; md5, sha1, sha512)", "hash hello", vopts=("algo",))
def t_hash(a, o):
    _need(a, 1, "hash TEXT")
    print(hashlib.new(o.get("algo", "sha256"), a[0].encode()).hexdigest())


@tool("time", "text", "time VALUE", "convert between unix time and ISO date (UTC); also 'now'", "time 1700000000")
def t_time(a, o):
    v = a[0] if a else "now"
    if v == "now":
        t = dt.datetime.now(dt.timezone.utc)
    elif re.fullmatch(r"-?\d+(\.\d+)?", v):
        x = float(v)
        t = dt.datetime.fromtimestamp(x / 1000 if x > 1e11 else x, dt.timezone.utc)
    else:
        try:
            t = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise Fail("use unix seconds/milliseconds or ISO like 2026-12-14T10:00:00Z", 2)
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
    print(f"iso: {t.astimezone(dt.timezone.utc).isoformat().replace('+00:00', 'Z')}\nunix: {int(t.timestamp())}\nweekday: {t.strftime('%A')}")


@tool("date-diff", "text", "date-diff A B", "time between two dates/times (ISO), in days, hours, minutes", "date-diff 2026-01-01 2026-12-17")
def t_date_diff(a, o):
    _need(a, 2, "date-diff A B")
    try:
        x, y = (dt.datetime.fromisoformat(s.replace("Z", "+00:00")) for s in a[:2])
    except ValueError:
        raise Fail("dates must be ISO: 2026-12-14 or 2026-12-14T10:00", 2)
    if (x.tzinfo is None) != (y.tzinfo is None):
        x, y = x.replace(tzinfo=None), y.replace(tzinfo=None)
    d = y - x
    s = d.total_seconds()
    print(f"{d.days} days {int(s % 86400 // 3600)} h {int(s % 3600 // 60)} min  (total {s / 86400:.2f} days, {s / 3600:.1f} hours, {int(s)} seconds)")


SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")


@tool("semver", "text", "semver bump VERSION major|minor|patch | semver cmp A B", "bump a version (pre-release and v prefix handled) or compare two versions", "semver bump 1.4.2 minor")
def t_semver(a, o):
    _need(a, 3, "semver bump VERSION PART | semver cmp A B")
    def parse(v):
        m = SEMVER.match(v.strip())
        if not m:
            raise Fail(f"{v!r} is not a semantic version (like 1.4.2 or v2.0.0-rc.1)")
        return m
    if a[0] == "bump":
        m = parse(a[1])
        ma, mi, pa = int(m.group(1)), int(m.group(2)), int(m.group(3))
        part = a[2]
        if part == "major":
            ma, mi, pa = ma + 1, 0, 0
        elif part == "minor":
            mi, pa = mi + 1, 0
        elif part == "patch":
            pa = pa if m.group(4) else pa + 1
        else:
            raise Fail("PART is major, minor or patch", 2)
        print(("v" if a[1].startswith("v") else "") + f"{ma}.{mi}.{pa}")
    elif a[0] == "cmp":
        def key(v):
            m = parse(v)
            pre = m.group(4)
            pk = [(0, int(x)) if x.isdigit() else (1, x) for x in pre.split(".")] if pre else None
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 1 if pre is None else 0, pk or [])
        x, y = key(a[1]), key(a[2])
        print(f"{a[1]} {'<' if x < y else '>' if x > y else '='} {a[2]}")
    else:
        raise Fail("use: semver bump VERSION PART  or  semver cmp A B", 2)


@tool("regex", "text", "regex PATTERN TEXT", "test a Python regex: match or not, each match with position and groups", "regex '(\\d+)-(\\d+)' 'pages 10-20'")
def t_regex(a, o):
    _need(a, 2, "regex PATTERN TEXT")
    try:
        rx = re.compile(a[0])
    except re.error as e:
        raise Fail(f"bad regex: {e}", 2)
    ms = list(rx.finditer(a[1]))
    if not ms:
        print("no match")
        return 1
    for m in ms[:20]:
        print(f"match {m.group(0)!r} at {m.start()}-{m.end()}" + (f" groups {m.groups()}" if m.groups() else "") + (f" named {m.groupdict()}" if m.groupdict() else ""))


@tool("calc", "text", "calc EXPR", "exact arithmetic: + - * / // % ** ( ), round, min, max, abs, sum (decimals exact; no names, no code)", "calc '(17.5 * 3 + 2) / 4'")
def t_calc(a, o):
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    expr = " ".join(a)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise Fail(f"not an expression: {expr!r}", 2)
    ops = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y, ast.Div: lambda x, y: x / y,
           ast.FloorDiv: lambda x, y: x // y, ast.Mod: lambda x, y: x % y, ast.Pow: lambda x, y: x ** y}
    fns = {"round": lambda x, n=0: round(x, int(n)), "min": min, "max": max, "abs": abs, "sum": lambda *x: sum(x)}
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return Decimal(str(n.value))
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            r_ = ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r_) > 1000:
                raise Fail("exponent too large")
            return ops[type(n.op)](ev(n.left), r_)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns and not n.keywords:
            return fns[n.func.id](*[ev(x) for x in n.args])
        raise Fail("only numbers, + - * / // % ** ( ) and round/min/max/abs/sum are allowed")
    try:
        v = ev(tree)
    except (ZeroDivisionError, ArithmeticError):
        raise Fail("division by zero")
    s = format(v.normalize(), "f") if isinstance(v, Decimal) else str(v)
    print(s.rstrip("0").rstrip(".") if "." in s else s)


@tool("urlcode", "text", "urlcode enc|dec TEXT", "percent-encode or decode text for URLs", "urlcode enc 'a b&c'")
def t_urlcode(a, o):
    _need(a, 2, "urlcode enc|dec TEXT")
    print(urllib.parse.quote(a[1], safe="") if a[0].startswith("enc") else urllib.parse.unquote(a[1]))


@tool("uniq-count", "text", "uniq-count FILE [--n N]", "most frequent lines in a file with counts (read only)", "uniq-count access.log --n 10", vopts=("n",))
def t_uniq_count(a, o):
    from collections import Counter
    c = Counter(l for l in read(P(a[0], kind="file")).split("\n") if l.strip())
    for l, n in c.most_common(int(o.get("n", 20))):
        print(f"{n:>7}  {l[:160]}")
    print(f"({sum(c.values())} lines, {len(c)} different)")


@tool("column", "text", "column FILE N [--sep SEP]", "print field N of every line (split by whitespace or --sep), like awk '{print $N}'", "column access.log 1", vopts=("sep",))
def t_column(a, o):
    _need(a, 2, "column FILE N")
    n = int(a[1])
    sep = o.get("sep")
    out = []
    for l in read(P(a[0], kind="file")).split("\n"):
        f = l.split(sep) if sep else l.split()
        if len(f) >= n >= 1:
            out.append(f[n - 1])
    show(out, nlim(o, 100), "lines")


# ============================================================ RETRIEVAL (light RAG over the project)
def _retrieval():
    try:
        from smallagent import retrieval as R
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import retrieval as R
    return R


@tool("map", "search", "map [QUERY]", "the files and line ranges most relevant to QUERY (keyword retrieval + imports and config files they use); no QUERY: project overview", "map 'port config'")
def t_map(a, o):
    R = _retrieval()
    q = " ".join(a)
    if not q:
        idx = R.Index(root()).build()
        by_dir = {}
        for rel, f in idx.files.items():
            d = rel.split("/")[0] + "/" if "/" in rel else "."
            by_dir.setdefault(d, []).append((rel, f["n"]))
        for d, fs in sorted(by_dir.items()):
            print(f"{d:<20} {len(fs):>4} files, {sum(n for _, n in fs):>6} lines   e.g. {', '.join(r for r, _ in sorted(fs)[:3])}")
        return
    hits = R.related(q, root(), k=int(o.get("n", 10)))
    if not hits:
        print(f"nothing matches {q!r} (try other words, or sa grep)")
        return 1
    for h in hits:
        why = f"used by {h['via']}" if h.get("via") else "matches: " + ", ".join(h["hits"][:4])
        print(f"{h['path']}:{h['start']}-{h['end']}" + (f" {h['label']}" if h["label"] and h["label"] not in ("file", "module level") else "") + f"  ({why})")


@tool("related", "search", "related QUERY", "like map, but also prints the best matching code (first 12 lines of the top 3 places)", "related 'add numbers'")
def t_related(a, o):
    _need(a, 1, "related QUERY")
    R = _retrieval()
    hits = R.related(" ".join(a), root(), k=6)
    if not hits:
        print("nothing matches")
        return 1
    for h in hits[:3]:
        p = root() / h["path"]
        lines = read(p).split("\n")
        print(f"== {h['path']}:{h['start']}-{h['end']}")
        for i in range(h["start"], min(h["end"], h["start"] + 11) + 1):
            if i - 1 < len(lines):
                print(f"{i:>5}  {lines[i - 1]}")
    rest = hits[3:]
    if rest:
        print("also: " + ", ".join(f"{h['path']}:{h['start']}" for h in rest))


# one line for the model's ENVIRONMENT block: costs about 40 tokens, tells it the toolbox exists
HINT = ("Toolbox: `sa` has about 120 exact, safe helper tools (edit with backup and undo, json/yaml/ini/.env/csv/sqlite, git, cron, "
        "logs, checks). Run them with run_shell; `sa help` lists them, `sa help <tool>` shows one.")


# ============================================================ help and main
CORE = [("find", ["map", "grep", "defs", "refs", "tree"]),
        ("read", ["lines", "outline", "func"]),
        ("edit", ["replace", "insert", "set-line", "undo"]),
        ("config", ["json-get", "json-set", "ini-set", "env-set", "yaml-check"]),
        ("check", ["lint", "test-one", "risky", "secrets"]),
        ("git", ["git-status", "git-conflicts", "git-restore"])]


def help_text(arg=None) -> str:
    if arg in TOOLS:
        t = TOOLS[arg]
        return (f"sa {t['usage']}\n  {t['doc']}\n  example: sa {t['example']}" +
                ("\n  changes files: yes (backup kept; sa undo reverts)" if t["writes"] or t["cat"] == "edit" else "\n  changes files: no"))
    if arg in CATS:
        return f"{arg}: {CAT_HELP[arg]}\n" + "\n".join(f"  {TOOLS[n]['usage']:<58} {TOOLS[n]['doc'][:70]}" for n in TOOLS if TOOLS[n]["cat"] == arg)
    if arg and arg != "all":
        near = difflib.get_close_matches(arg, list(TOOLS) + CATS, 3, 0.5)
        return f"error: no tool or category {arg!r}" + (f" (did you mean: {', '.join(near)}?)" if near else "")
    if arg is None:
        lines = [f"sa: {len(TOOLS)} tools. The most useful (details: sa help <tool>; everything: sa help all):"]
        for title, names in CORE:
            lines.append(f"{title}: " + "  ".join(TOOLS[n]["usage"] for n in names))
        lines.append("Every change is backed up: sa undo reverts the last one. Paths must stay inside the workspace.")
        return "\n".join(lines)
    lines = [f"sa: {len(TOOLS)} tools. Usage: sa <tool> [args]   Details: sa help <tool> or sa help <category>"]
    for c in CATS:
        lines.append(f"{c} ({CAT_HELP[c]}): " + " ".join(n for n in TOOLS if TOOLS[n]["cat"] == c))
    lines.append("Every change is backed up: sa undo reverts the last one. Paths must stay inside the workspace.")
    return "\n".join(lines)


def parse_args(spec, argv):
    a, o, i = [], {}, 0
    while i < len(argv):
        x = argv[i]
        if x == "--":
            a += argv[i + 1:]
            break
        if x.startswith("--") and len(x) > 2:
            k, eq, v = x[2:].partition("=")
            k = k.replace("-", "_")
            if eq:
                o[k] = v
            elif k in spec["vopts"] and i + 1 < len(argv):
                o[k] = argv[i + 1]
                i += 1
            else:
                o[k] = True
        elif x in ("-i",) :
            o["i"] = True
        elif x == "-n" and i + 1 < len(argv):
            o["n"] = argv[i + 1]
            i += 1
        else:
            a.append(x)
        i += 1
    return a, o


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(help_text(argv[1] if len(argv) > 1 else None))
        return 0 if len(argv) < 2 or argv[1] in TOOLS or argv[1] in CATS or argv[1] == "all" else 2
    name = argv[0].lower().replace("_", "-")
    if name not in TOOLS:
        near = difflib.get_close_matches(name, list(TOOLS), 3, 0.5)
        print(f"error: no tool {argv[0]!r}" + (f" (did you mean: {', '.join(near)}?)" if near else "") + ". List: sa help")
        return 2
    spec = TOOLS[name]
    a, o = parse_args(spec, argv[1:])
    if o.get("help"):
        print(help_text(name))
        return 0
    try:
        rc = spec["f"](a, o)
        return int(rc or 0)
    except Fail as e:
        print(f"error: {e}")
        if e.code == 2:
            print(f"usage: sa {spec['usage']}")
        return e.code
    except (ValueError, IndexError) as e:
        print(f"error: {e}\nusage: sa {spec['usage']}")
        return 2
    except PermissionError as e:
        print(f"error: permission denied: {e.filename or e}")
        return 1
    except OSError as e:
        print(f"error: {e.strerror or e}: {getattr(e, 'filename', '') or ''}")
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as e:                     # a bug in a tool must still give the model a clear line, never a stack dump
        print(f"error: sa {name} failed unexpectedly: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    sys.exit(main())
