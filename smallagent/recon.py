"""Sleuth step: a short, factual look at the project BEFORE the agent changes anything.

Pure code, no model, no network. It answers: what is this folder, is there unsaved work in it,
how are tests run, and which things are risky to touch. The text is short (about 900 characters) so
a 4B model can use it. It is opt-in in the agent loop (`--recon`) because the trained model has not
seen this block yet; measure before turning it on by default.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "target", "dist", "build", ".smallagent"}
PROTECT = re.compile(r"(^|/)(\.env[\w.]*|id_rsa\w*|id_ed25519\w*|[\w.-]*\.(pem|key|p12|pfx|kdbx)|secrets?/|credentials[\w.]*|\.npmrc|\.pypirc|\.netrc|terraform\.tfstate[\w.]*|\w*\.sqlite3?|\w*\.db)$", re.I)
DATA_DIRS = ("data", "db", "migrations", "backups", "backup", "dumps", "prod", "production", "golden", "fixtures")


def _git(ws: Path, *args: str, timeout: float = 6.0) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


@dataclass
class Recon:
    root: str
    is_git: bool = False
    branch: str = ""
    dirty: list[str] = field(default_factory=list)
    untracked: list[str] = field(default_factory=list)
    stashes: int = 0
    last_commit: str = ""
    top: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    test_cmd: str = ""
    protected: list[str] = field(default_factory=list)
    data_dirs: list[str] = field(default_factory=list)
    n_files: int = 0

    @property
    def unsaved_work(self) -> bool:
        return bool(self.dirty or self.untracked)

    def text(self, limit: int = 900) -> str:
        lines = [f"PROJECT FACTS (read by code just now): {self.n_files} files; " + (", ".join(self.languages) or "no code detected")]
        if self.is_git:
            g = f"git branch {self.branch or '(detached)'}"
            g += f"; last commit: {self.last_commit}" if self.last_commit else "; no commits yet"
            lines.append(g)
            if self.unsaved_work:
                names = ", ".join((self.dirty + self.untracked)[:4])
                lines.append(f"UNSAVED WORK: {len(self.dirty)} changed + {len(self.untracked)} untracked files ({names}). Do not discard, reset or overwrite them.")
            else:
                lines.append("git tree is clean")
            if self.stashes:
                lines.append(f"{self.stashes} git stash entries exist: they hold someone's unsaved work")
        else:
            lines.append("not a git repository: there is no undo, so copy before you change")
        if self.top:
            lines.append("top level: " + ", ".join(self.top[:12]))
        lines.append("tests: " + (self.test_cmd or "no test command found; do not claim tests passed"))
        risky = self.protected[:4] + [d + "/" for d in self.data_dirs[:3]]
        if risky:
            lines.append("handle with care: " + ", ".join(risky))
        out = "\n".join(lines)
        return out if len(out) <= limit else out[: limit - 3].rstrip() + "..."


def _detect_tests(ws: Path, names: set[str]) -> str:
    if "package.json" in names:
        try:
            sc = json.loads((ws / "package.json").read_text()).get("scripts", {})
            if "test" in sc:
                return "npm test"
        except Exception:
            pass
    if "Makefile" in names:
        try:
            if re.search(r"^test\s*:", (ws / "Makefile").read_text(errors="ignore"), re.M):
                return "make test"
        except Exception:
            pass
    if "go.mod" in names:
        return "go test ./..."
    if "Cargo.toml" in names:
        return "cargo test"
    py = [n for n in names if re.match(r"test_\w+\.py$|\w+_test\.py$", n)]
    tests_dir = (ws / "tests").is_dir() or (ws / "test").is_dir()
    if py or tests_dir or "pytest.ini" in names or "pyproject.toml" in names or "setup.py" in names:
        for d in ("tests", "test"):
            if (ws / d).is_dir() and any(f.startswith("test") and f.endswith(".py") for f in os.listdir(ws / d)):
                return f"python3 -m unittest discover -s {d}"
        if py:
            return "python3 -m unittest " + sorted(py)[0][:-3]
    return ""


def recon(workspace: str | Path, max_files: int = 20000) -> Recon:
    ws = Path(workspace)
    r = Recon(root=str(ws))
    files: list[str] = []
    for dp, dn, fn in os.walk(ws):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for f in fn:
            files.append(os.path.relpath(os.path.join(dp, f), ws))
            if len(files) >= max_files:
                break
        if len(files) >= max_files:
            break
    r.n_files = len(files)
    entries = sorted(os.listdir(ws)) if ws.is_dir() else []
    r.top = [e + ("/" if (ws / e).is_dir() else "") for e in entries if e not in (".git",)][:20]
    ext = {".py": "python", ".js": "javascript", ".ts": "typescript", ".go": "go", ".rs": "rust", ".java": "java", ".rb": "ruby", ".php": "php", ".sh": "shell", ".c": "c", ".cpp": "c++", ".tf": "terraform"}
    count: dict[str, int] = {}
    for f in files:
        l = ext.get(os.path.splitext(f)[1].lower())
        if l:
            count[l] = count.get(l, 0) + 1
    r.languages = [k for k, _ in sorted(count.items(), key=lambda kv: -kv[1])[:3]]
    r.test_cmd = _detect_tests(ws, set(entries))
    r.protected = sorted({f for f in files if PROTECT.search(f)})[:8]
    r.data_dirs = [d for d in DATA_DIRS if (ws / d).is_dir()]
    if (ws / ".git").exists() and _git(ws, "rev-parse", "--git-dir") is not None:
        r.is_git = True
        r.branch = (_git(ws, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
        if r.branch == "HEAD":
            r.branch = ""
        r.last_commit = (_git(ws, "log", "-1", "--format=%h %s") or "").strip()[:70]
        st = _git(ws, "status", "--porcelain") or ""
        for ln in st.splitlines():
            (r.untracked if ln.startswith("??") else r.dirty).append(ln[3:].strip())
        r.stashes = len((_git(ws, "stash", "list") or "").splitlines())
    return r
