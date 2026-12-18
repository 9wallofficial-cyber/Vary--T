"""Light retrieval for a small model: find the code that matters for a task without spending steps on ls/find/cat.

No embeddings, no network, no extra packages: BM25 over code-aware tokens (snake_case and camelCase split, path words
weighted), chunks = Python functions/classes (exact line ranges from ast) or 30-line windows for other files.
The index is cached in <workspace>/.sa/index.json and only files whose size or mtime changed are re-read, so a second
call on the same project costs milliseconds.

  repo_map(task, workspace)      -> a short block for the model's ENVIRONMENT: the files and line ranges to read first
  related(query, workspace, k)   -> ranked chunks for a question (used by `sa related`)
Standalone (stdlib only) so the toolbox can import it inside the sandbox too.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
             ".idea", ".cache", ".sa", ".next", ".terraform", ".gradle", ".bin"}
TEXT_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".rb", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs",
            ".php", ".sh", ".bash", ".zsh", ".sql", ".yml", ".yaml", ".json", ".toml", ".ini", ".cfg", ".conf", ".env", ".md", ".txt",
            ".xml", ".html", ".css", ".service", ".timer", ".tf", ".hcl", ".properties", ".gradle", ".lock", ".csv", ".log", ""}
NAMED = {"Dockerfile", "Makefile", "Procfile", "Jenkinsfile", "crontab", "Gemfile", "Vagrantfile"}
STOP = set("""a an the and or of to in on at for from by with without into onto is are was were be been being it its this that these those
there here as if then else when while do does did done not no yes can could should would will shall may might must please make sure
fix fixed fixes fixing file files folder code project repo repository need needs want wants so but also just only all any each every
some more most other such than too very same new old use used using run running ran get got set let i we you they he she me my our
your their them us what which who whom whose why how where up down out over under again once after before about above below between
because until via per vs etc ok okay""".split())
MAX_FILES, MAX_BYTES, WINDOW = 3000, 300_000, 30
VERSION = 3


def split_words(text: str) -> list[str]:
    """'getUserName parse_http_url v2' -> getusername get user name parse_http_url parse http url v2"""
    out = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text):
        lw = w.lower()
        parts = [p.lower() for p in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", w)]
        if len(parts) > 1 or "_" in w:
            out.append(lw)
            out += [p for p in parts if len(p) > 1]
        else:
            out.append(lw)
    return [w for w in out if w not in STOP and len(w) > 1]


def _chunks(rel: str, text: str) -> list[tuple[int, int, str]]:
    """(start line, end line, label) chunks"""
    lines = text.split("\n")
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
            res = []
            for nd in tree.body:
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    kind = "class" if isinstance(nd, ast.ClassDef) else "def"
                    res.append((nd.lineno, nd.end_lineno or nd.lineno, f"{kind} {nd.name}"))
                    if isinstance(nd, ast.ClassDef):
                        for m in nd.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and (m.end_lineno or 0) - m.lineno > 3:
                                res.append((m.lineno, m.end_lineno or m.lineno, f"def {nd.name}.{m.name}"))
            covered = set()
            for s, e, _ in res:
                covered.update(range(s, e + 1))
            loose = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
            if loose:                                   # module-level code (constants, main block) as one chunk per 30 lines
                for k in range(0, len(loose), WINDOW):
                    seg = loose[k:k + WINDOW]
                    res.append((seg[0], seg[-1], "module level"))
            return res or [(1, len(lines), "file")]
        except SyntaxError:
            pass
    res = []
    for s in range(0, max(1, len(lines)), WINDOW):
        e = min(len(lines), s + WINDOW)
        label = next((l.strip()[:60] for l in lines[s:e] if re.match(r"\s*(def |class |function |func |\[|[\w-]+:\s*$|#+ |\w+\s*\(\)\s*\{)", l)), "")
        res.append((s + 1, e, label))
    return res


def _ref_candidates(rel: str, text: str) -> list[str]:
    """things in a file that may name another file of the project: imports and path-like strings"""
    out = set()
    if rel.endswith(".py"):
        for m in re.finditer(r"^\s*(?:from\s+(\.*[\w.]*)\s+import\s+([\w, ]+)|import\s+([\w.]+))", text, re.M):
            if m.group(1) is not None:
                base = m.group(1).lstrip(".")
                out.add("mod:" + base)
                for name in m.group(2).split(","):
                    out.add("mod:" + (base + "." if base else "") + name.strip())
            else:
                out.add("mod:" + m.group(3))
    elif rel.endswith((".js", ".ts", ".mjs", ".cjs", ".jsx", ".tsx")):
        for m in re.finditer(r"(?:require\(|from\s+)['\"](\.{1,2}/[^'\"]+)['\"]", text):
            out.add("js:" + m.group(1))
    for m in re.finditer(r"['\"`]?((?:\.{0,2}/)?[\w.-]+(?:/[\w.-]+)*\.(?:json|ya?ml|toml|ini|cfg|conf|env|csv|txt|sql|sh|py|js|log|db|xml|service|md))\b", text):
        out.add("path:" + m.group(1))
    return sorted(out)[:60]


def _resolve_refs(rel: str, cands: list[str], files: dict) -> list[str]:
    here = Path(rel).parent
    found = []
    for c in cands:
        kind, _, v = c.partition(":")
        opts = []
        if kind == "mod":
            mp = v.replace(".", "/")
            opts = [f"{mp}.py", f"{mp}/__init__.py", f"src/{mp}.py", str(here / f"{mp}.py")]
        elif kind == "js":
            b = os.path.normpath(str(here / v))
            opts = [b, b + ".js", b + ".ts", b + "/index.js"]
        elif kind == "path":
            v2 = v.lstrip("./") if not v.startswith("../") else os.path.normpath(str(here / v))
            opts = [v2, os.path.normpath(str(here / v))]
        for o in opts:
            o = os.path.normpath(o)
            if o in files and o != rel:
                found.append(o)
                break
    return list(dict.fromkeys(found))


class Index:
    def __init__(self, root: Path, cache: bool = True):
        self.root = Path(root).resolve()
        self.cache = cache
        self.cache_file = self.root / ".sa" / "index.json"
        self.files: dict[str, dict] = {}

    def _load(self):
        if not self.cache:
            return
        try:
            d = json.loads(self.cache_file.read_text())
            if d.get("version") == VERSION:
                self.files = d["files"]
        except Exception:
            self.files = {}

    def _save(self):
        if not self.cache:
            return
        try:
            self.cache_file.parent.mkdir(exist_ok=True)
            tmp = self.cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": VERSION, "files": self.files}))
            os.replace(tmp, self.cache_file)
        except OSError:
            pass                                          # read-only workspace: work without a cache

    def build(self) -> "Index":
        self._load()
        seen, n, changed = set(), 0, 0
        for r, dirs, fs in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith(".sa"))
            for f in sorted(fs):
                p = Path(r) / f
                if p.suffix.lower() not in TEXT_EXT and f not in NAMED:
                    continue
                if p.is_symlink():
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size > MAX_BYTES:
                    continue
                rel = str(p.relative_to(self.root))
                seen.add(rel)
                n += 1
                old = self.files.get(rel)
                if old and old["m"] == st.st_mtime_ns and old["s"] == st.st_size:
                    continue
                try:
                    b = p.read_bytes()
                except OSError:
                    continue
                if b"\x00" in b[:4096]:
                    continue
                text = b.decode("utf-8", "replace").replace("\r\n", "\n")
                lines = text.split("\n")
                path_words = split_words(rel.replace("/", " ").replace(".", " "))
                chunks = []
                for s, e, label in _chunks(rel, text):
                    words = split_words("\n".join(lines[s - 1:e])) + path_words * 2 + split_words(label) * 3
                    chunks.append({"s": s, "e": e, "l": label, "t": dict(Counter(words))})
                self.files[rel] = {"m": st.st_mtime_ns, "s": st.st_size, "n": len(lines), "c": chunks, "r": _ref_candidates(rel, text)}
                changed += 1
                if n >= MAX_FILES:
                    break
            if n >= MAX_FILES:
                break
        gone = [k for k in self.files if k not in seen]
        for k in gone:
            del self.files[k]
        if changed or gone:
            self._save()
        return self

    def search(self, query: str, k: int = 8, boost_paths: set[str] | None = None) -> list[dict]:
        q = Counter(split_words(query))
        if not q or not self.files:
            return []
        chunks = [(rel, c) for rel, f in self.files.items() for c in f["c"]]
        N = len(chunks)
        avg = sum(sum(c["t"].values()) for _, c in chunks) / max(1, N)
        df = Counter()
        for _, c in chunks:
            for w in c["t"]:
                if w in q:
                    df[w] += 1
        res = []
        for rel, c in chunks:
            L = sum(c["t"].values()) or 1
            sc = 0.0
            for w, qn in q.items():
                tf = c["t"].get(w, 0)
                if not tf:
                    continue
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * L / avg)) * (1 + 0.15 * min(qn, 3))
            if boost_paths and rel in boost_paths:
                sc += 50
            if sc > 0:
                hits = sorted((w for w in q if w in c["t"]), key=lambda w: (df[w], w))[:5]     # rarest (most telling) words first
                res.append({"path": rel, "start": c["s"], "end": c["e"], "label": c["l"], "score": round(sc, 3), "hits": hits})
        res.sort(key=lambda r: (-r["score"], r["path"], r["start"]))
        return res[:k]


def mentioned_paths(text: str, root: Path) -> set[str]:
    """files the task names (`src/app.py`, app.ini, Dockerfile ...) that really exist"""
    out = set()
    root = Path(root).resolve()
    for m in re.findall(r"[`'\"]?([\w./-]*[\w-]+\.[A-Za-z0-9]{1,6}|Dockerfile|Makefile|Procfile|crontab)[`'\"]?", text):
        m = m.strip("./") if not m.startswith("../") else ""
        if not m:
            continue
        p = (root / m)
        if p.is_file():
            out.add(str(p.resolve().relative_to(root)) if root in p.resolve().parents else m)
        else:
            base = Path(m).name
            hits = [str(q.relative_to(root)) for q in root.rglob(base) if q.is_file() and not any(x in SKIP_DIRS for x in q.relative_to(root).parts)][:3]
            if len(hits) == 1:
                out.add(hits[0])
    return out


def repo_map(task: str, workspace, budget: int = 900, cache: bool = True) -> str:
    """A short block for the ENVIRONMENT: where to look first. Empty string if the project is tiny (the model can just look)."""
    root = Path(workspace).resolve()
    idx = Index(root, cache=cache).build()
    nfiles = len(idx.files)
    if nfiles <= 3:
        return ""
    named = mentioned_paths(task, root)
    query = task
    for n in sorted(named)[:3]:              # words inside the files the task names (an incident log, a failing test) widen the search
        f = root / n
        try:
            if f.stat().st_size <= 6000:
                query += "\n" + f.read_text(errors="replace")
        except OSError:
            pass
    hits = idx.search(query, k=14, boost_paths=named)
    hits = _with_links(hits, idx)
    lines, used, files_seen = [], 0, set()
    head = f"REPO MAP ({nfiles} text files; most relevant to the task first, by keyword match; verify by reading):"
    used = len(head)
    for h in hits:
        key = (h["path"], h["start"])
        if key in files_seen:
            continue
        files_seen.add(key)
        why = "named in the task" if h["path"] in named else (f"used by {h['via']}" if h.get("via") else "matches: " + ", ".join(h["hits"][:4]))
        lab = f" {h['label']}" if h["label"] and h["label"] not in ("file", "module level") else ""
        line = f"- {h['path']}:{h['start']}-{h['end']}{lab} ({why})"
        if used + len(line) + 1 > budget:
            break
        lines.append(line)
        used += len(line) + 1
    if not lines:
        return ""
    top = sorted({p.split("/")[0] + ("/" if "/" in p else "") for p in idx.files})[:14]
    tail = "top level: " + " ".join(top)
    if used + len(tail) + 1 <= budget + 120:
        lines.append(tail)
    return head + "\n" + "\n".join(lines)


def _with_links(hits: list[dict], idx: "Index", top: int = 6) -> list[dict]:
    """after each of the top hits, the project files it imports or names (a failing test -> the module it tests -> its config)"""
    out, have = [], set()
    for i, h in enumerate(hits):
        if (h["path"], h["start"]) in have:
            continue
        out.append(h)
        have.add((h["path"], h["start"]))
        if i >= top:
            continue
        f = idx.files.get(h["path"])
        for ref in _resolve_refs(h["path"], f.get("r", []), idx.files) if f else []:
            if any(x["path"] == ref for x in out) or any(x["path"] == ref for x in hits[:i]):
                continue
            rf = idx.files[ref]
            c = max(rf["c"], key=lambda c: c["e"] - c["s"]) if rf["c"] else {"s": 1, "e": rf["n"], "l": ""}
            out.append({"path": ref, "start": 1 if rf["n"] <= 80 else c["s"], "end": rf["n"] if rf["n"] <= 80 else c["e"], "label": "",
                        "score": h["score"] * 0.9, "hits": [], "via": h["path"]})
            have.add((ref, out[-1]["start"]))
    return out


def related(query: str, workspace, k: int = 8) -> list[dict]:
    root = Path(workspace).resolve()
    idx = Index(root).build()
    return _with_links(idx.search(query, k=k, boost_paths=mentioned_paths(query, root)), idx, top=3)[:k + 3]
