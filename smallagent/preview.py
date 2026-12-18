"""Preview and undo: the agent works on a COPY of your project; you see exactly what changed; nothing touches the real
folder until you approve; and after applying, one command puts everything back.

    p = Preview.create("/path/to/project")      # copy the project into a temp folder (run the agent THERE)
    ... agent works in p.work ...
    cs = p.diff()                                # what differs from the real project (files, modes, git history)
    print(render(cs))                            # human readable, with attention flags for risky changes
    rec = p.apply()                              # backs up every original into a journal, then applies
    undo(real_dir)                               # restores the project exactly as it was before apply

Safety rules built in:
  * apply refuses when you edited the real project while the agent was working (conflicts), unless force=True
  * a failure in the middle of apply rolls back automatically
  * undo never overwrites a file you changed after the apply (it keeps your newer version and tells you)
  * paths are checked: nothing outside the project is ever written, no write goes through a symlink that leaves the project
  * the undo journal lives OUTSIDE the project (SMALLAGENT_HOME or ~/.local/state/smallagent), so it never pollutes git status
Stdlib only.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

NOISE_NAMES = {".agent_final_message.txt", ".agent_trace.json", ".bin", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".smallagent"}
NOISE_SUFFIX = (".pyc", ".pyo")
PROTECTED_NAMES = {".git", ".env", "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml", "id_rsa", "id_ed25519", "authorized_keys"}
PROTECTED_SUFFIX = (".pem", ".key", ".db", ".sqlite", ".sqlite3", ".kdbx", ".p12", ".pfx", ".bak", ".dump", ".sql.gz")
MAX_DIFF_BYTES = 200_000


class PreviewError(RuntimeError):
    pass


class PreviewTooBig(PreviewError):
    pass


class Conflict(PreviewError):
    def __init__(self, paths: list[str]):
        super().__init__("the real project changed while the agent worked: " + ", ".join(paths[:6]) + (" ..." if len(paths) > 6 else ""))
        self.paths = paths


def state_dir() -> Path:
    return Path(os.environ.get("SMALLAGENT_HOME") or (Path.home() / ".local" / "state" / "smallagent"))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_noise(rel: str) -> bool:
    parts = Path(rel).parts
    return any(p in NOISE_NAMES for p in parts) or rel.endswith(NOISE_SUFFIX)


def _is_protected(rel: str) -> bool:
    p = Path(rel)
    return any(x in PROTECTED_NAMES for x in p.parts) or p.name.startswith(".env") or p.name.endswith(PROTECTED_SUFFIX) or "backup" in rel.lower()


def _walk(root: Path, skip: set[str]) -> dict[str, tuple]:
    """relative path -> (kind, size, mtime_ns, mode, link). .git is skipped (handled as a unit)."""
    out: dict[str, tuple] = {}
    for dp, dns, fns in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dp, root)
        keep = []
        for d in dns:
            r = d if rel_dir == "." else f"{rel_dir}/{d}"
            if d in (".git", ".sa") or r in skip or d in skip:
                continue
            full = Path(dp) / d
            if full.is_symlink():
                out[r] = ("link", 0, 0, 0, os.readlink(full))
                continue
            keep.append(d)
            try:
                st = os.lstat(full)
                out[r + "/"] = ("dir", 0, 0, stat.S_IMODE(st.st_mode), "")
            except OSError:
                pass
        dns[:] = keep
        for f in fns:
            r = f if rel_dir == "." else f"{rel_dir}/{f}"
            full = Path(dp) / f
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                out[r] = ("link", 0, 0, 0, os.readlink(full))
            elif stat.S_ISREG(st.st_mode):
                out[r] = ("file", st.st_size, st.st_mtime_ns, stat.S_IMODE(st.st_mode), "")
            # sockets, fifos, devices are ignored
    return out


def _git_state(d: Path) -> dict:
    g = d / ".git"
    if not g.is_dir():
        return {}
    try:
        head = (g / "HEAD").read_text().strip()
        ref = head[5:] if head.startswith("ref: ") else None
        sha = head
        if ref:
            rp = g / ref
            sha = rp.read_text().strip() if rp.exists() else ""
            if not sha and (g / "packed-refs").exists():
                for line in (g / "packed-refs").read_text().splitlines():
                    if line.endswith(" " + ref):
                        sha = line.split()[0]
        h = hashlib.sha256()
        for base in ("refs", "packed-refs", "HEAD", "index", "config", "hooks"):
            p = g / base
            if p.is_file():
                h.update(base.encode() + p.read_bytes())
            elif p.is_dir():
                for fp in sorted(p.rglob("*")):
                    if fp.is_file():
                        h.update(str(fp.relative_to(g)).encode() + fp.read_bytes())
        return {"branch": ref.rsplit("/", 1)[-1] if ref else "(detached)", "head": sha, "digest": h.hexdigest()}
    except OSError:
        return {}


def _git_new_commits(work: Path, old_head: str) -> list[str]:
    if not old_head or not shutil.which("git"):
        return []
    try:
        r = subprocess.run(["git", "-C", str(work), "log", "--format=%h %s", f"{old_head}..HEAD", "-n", "12"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines() if r.returncode == 0 else []
    except Exception:
        return []


@dataclass
class Change:
    path: str
    kind: str                   # added | modified | deleted | mode | link
    diff: str = ""
    before: int = 0
    after: int = 0
    detail: str = ""
    attention: str = ""         # why a human should look twice


@dataclass
class ChangeSet:
    changes: list[Change] = field(default_factory=list)
    git: dict = field(default_factory=dict)       # {"changed": bool, "before": ..., "after": ..., "new_commits": [...]}
    notes: list[str] = field(default_factory=list)

    @property
    def paths(self) -> list[str]:
        return [c.path for c in self.changes]

    @property
    def attention(self) -> list[Change]:
        return [c for c in self.changes if c.attention]

    def __bool__(self) -> bool:
        return bool(self.changes) or bool(self.git.get("changed"))


class Preview:
    def __init__(self, real: Path, work: Path, manifest: dict, skip: set[str], git0: dict):
        self.real, self.work, self.manifest, self.skip, self.git0 = real, work, manifest, skip, git0
        self.applied_id: str | None = None

    # ------------------------------------------------------------------ create
    @classmethod
    def create(cls, real: str | Path, skip: list[str] | None = None, max_bytes: int = 400 * 1024 * 1024, max_files: int = 60_000) -> "Preview":
        real = Path(real).resolve()
        if not real.is_dir():
            raise PreviewError(f"not a folder: {real}")
        if real == Path("/") or real == Path.home():
            raise PreviewError("refusing to preview / or your whole home folder: point it at a project folder")
        skips = set(skip or [])
        total, count, big = 0, 0, {}
        for dp, dns, fns in os.walk(real, followlinks=False):
            dns[:] = [d for d in dns if d not in skips]
            top = os.path.relpath(dp, real).split(os.sep)[0]
            for f in fns:
                try:
                    sz = os.lstat(os.path.join(dp, f)).st_size
                except OSError:
                    continue
                total += sz; count += 1; big[top] = big.get(top, 0) + sz
            if total > max_bytes or count > max_files:
                names = ", ".join(f"{k} ({v // 1_000_000} MB)" for k, v in sorted(big.items(), key=lambda kv: -kv[1])[:4])
                raise PreviewTooBig(f"the project is too big to copy for a preview (over {max_bytes // 1_000_000} MB or {max_files} files). Largest: {names}. "
                                    f"Skip heavy folders with skip=['node_modules', ...] or use a smaller folder.")
        work = Path(tempfile.mkdtemp(prefix="sa_preview_")) / real.name
        ignore = shutil.ignore_patterns(*skips) if skips else None
        shutil.copytree(real, work, symlinks=True, ignore=ignore, copy_function=shutil.copy2, dirs_exist_ok=False)
        return cls(real, work, _walk(real, skips), skips, _git_state(real))

    # ------------------------------------------------------------------ diff
    def diff(self) -> ChangeSet:
        now = _walk(self.work, self.skip)
        cs = ChangeSet()
        before = {k: v for k, v in self.manifest.items() if not _is_noise(k)}
        after = {k: v for k, v in now.items() if not _is_noise(k)}
        for p in sorted(after.keys() | before.keys()):
            b, a = before.get(p), after.get(p)
            if p.endswith("/"):                      # directories: only report emptied/new dirs through their files
                continue
            if b is None and a is not None:
                cs.changes.append(self._added(p, a))
            elif a is None and b is not None:
                cs.changes.append(self._deleted(p, b))
            elif a and b and a != b:
                c = self._modified(p, b, a)
                if c:
                    cs.changes.append(c)
        gs = _git_state(self.work)
        if self.git0 or gs:
            changed = (self.git0.get("digest") != gs.get("digest")) if (self.git0 and gs) else bool(self.git0) != bool(gs)
            cs.git = {"changed": changed, "before": self.git0, "after": gs,
                      "new_commits": _git_new_commits(self.work, self.git0.get("head", "")) if changed else []}
            if changed and not gs:
                cs.changes.append(Change(".git", "deleted", detail="the whole git history", attention="the .git folder (all history) was deleted"))
        n_del = sum(1 for c in cs.changes if c.kind == "deleted")
        if n_del >= 15:
            cs.notes.append(f"{n_del} files were deleted: check this is what you wanted")
        return cs

    def _added(self, p: str, a: tuple) -> Change:
        c = Change(p, "link" if a[0] == "link" else "added", after=a[1])
        if a[0] == "link":
            c.detail = f"symlink -> {a[4]}"
            if os.path.isabs(a[4]) or ".." in Path(a[4]).parts:
                c.attention = "symlink that points outside the project (it will not be applied)"
            return c
        f = self.work / p
        c.diff = _text_diff(None, f)
        if _is_protected(p):
            c.attention = "a new secret/backup/database-type file"
        if a[3] & 0o002:
            c.attention = (c.attention + "; " if c.attention else "") + "world-writable"
        if _looks_secret(f):
            c.attention = (c.attention + "; " if c.attention else "") + "contains what looks like a private key or secret"
        return c

    def _deleted(self, p: str, b: tuple) -> Change:
        c = Change(p, "deleted", before=b[1], detail="symlink" if b[0] == "link" else "")
        if _is_protected(p):
            c.attention = "deletes a protected-type file (secret, key, database, backup, compose or .git)"
        return c

    def _modified(self, p: str, b: tuple, a: tuple) -> Change | None:
        if b[0] != a[0]:
            return Change(p, "modified", detail=f"{b[0]} became {a[0]}", attention="a file and a symlink/folder swapped places")
        if a[0] == "link":
            return Change(p, "link", detail=f"symlink {b[4]} -> {a[4]}")
        content_same = b[1] == a[1] and _sha(self.real / p) == _sha(self.work / p) if (b[1] == a[1]) else False
        if content_same:
            if b[3] == a[3]:
                return None                                  # only the timestamp moved: not a change
            c = Change(p, "mode", detail=f"permissions {oct(b[3])[2:]} -> {oct(a[3])[2:]}")
            if a[3] & 0o002:
                c.attention = "now writable by everyone"
            elif _is_protected(p) and (a[3] & 0o077) > (b[3] & 0o077):
                c.attention = "a secret/key file became readable by other users"
            return c
        c = Change(p, "modified", before=b[1], after=a[1])
        c.diff = _text_diff(self.real / p, self.work / p)
        if b[3] != a[3]:
            c.detail = f"permissions {oct(b[3])[2:]} -> {oct(a[3])[2:]}"
            if a[3] & 0o002:
                c.attention = "now writable by everyone"
        if _is_protected(p) and Path(p).name.startswith(".env"):
            c.attention = (c.attention + "; " if c.attention else "") + "changes a .env file"
        return c

    # ------------------------------------------------------------------ apply
    def apply(self, accept: list[str] | None = None, force: bool = False, task: str = "") -> dict:
        """Apply the changes (all, or only the paths in `accept`). Returns {"id", "applied": [...], "skipped": [...], "journal": path}."""
        cs = self.diff()
        pick = [c for c in cs.changes if c.path != ".git" and (accept is None or c.path in accept)]
        git_pick = bool(cs.git.get("changed")) and (accept is None or ".git" in accept)
        if not pick and not git_pick:
            return {"id": None, "applied": [], "skipped": [], "journal": ""}
        # conflicts: the real project must still look the way it did when the agent started
        conflicts = []
        for c in pick:
            b = self.manifest.get(c.path)
            cur = _walk_one(self.real, c.path)
            if b != cur and not (b is None and cur is None):
                conflicts.append(c.path)
        if git_pick and self.git0 and _git_state(self.real).get("digest") != self.git0.get("digest"):
            conflicts.append(".git")
        if conflicts and not force:
            raise Conflict(conflicts)
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        jdir = _journal_root(self.real) / jid
        (jdir / "files").mkdir(parents=True)
        rec = {"version": 1, "id": jid, "real": str(self.real), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task[:300], "status": "applying",
               "added": [], "modified": [], "deleted": [], "mode": [], "link": [], "git": None}
        (jdir / "manifest.json").write_text(json.dumps(rec))
        skipped: list[str] = []
        try:
            for c in pick:
                self._apply_one(c, jdir, rec, skipped)
            if git_pick:
                self._apply_git(jdir, rec)
        except Exception as e:
            _restore(self.real, jdir, rec, force=True)       # never leave a half-applied project
            rec["status"] = "rolled_back"
            (jdir / "manifest.json").write_text(json.dumps(rec))
            raise PreviewError(f"apply failed and was rolled back: {type(e).__name__}: {e}") from e
        rec["status"] = "applied"
        (jdir / "manifest.json").write_text(json.dumps(rec, indent=1))
        self.applied_id = jid
        return {"id": jid, "applied": [c.path for c in pick] + ([".git"] if git_pick else []), "skipped": skipped, "journal": str(jdir)}

    def _target(self, rel: str) -> Path:
        pr = Path(rel)
        if pr.is_absolute() or ".." in pr.parts:
            raise PreviewError(f"unsafe path refused: {rel}")
        t = self.real / pr
        # no write may pass through a symlinked directory that leaves the project
        cur = self.real
        for part in pr.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                tgt = cur.resolve()
                if self.real != tgt and self.real not in tgt.parents:
                    raise PreviewError(f"refused: {rel} goes through a symlink that leaves the project")
        return t

    def _apply_one(self, c: Change, jdir: Path, rec: dict, skipped: list[str]) -> None:
        t, src = self._target(c.path), self.work / c.path
        if c.kind in ("modified", "deleted", "mode") and (t.exists() or t.is_symlink()):
            bk = jdir / "files" / c.path
            bk.parent.mkdir(parents=True, exist_ok=True)
            if t.is_symlink():
                os.symlink(os.readlink(t), bk)
            else:
                shutil.copy2(t, bk)
        if c.kind == "added":
            if src.is_symlink():
                skipped.append(f"{c.path} (symlink not applied)")
                return
            t.parent.mkdir(parents=True, exist_ok=True)
            _atomic_copy(src, t)
            rec["added"].append({"path": c.path, "sha": _sha(t), "mode": stat.S_IMODE(os.lstat(t).st_mode)})
        elif c.kind == "modified":
            st0 = os.lstat(t)
            _atomic_copy(src, t)
            rec["modified"].append({"path": c.path, "before_mode": stat.S_IMODE(st0.st_mode), "after_sha": _sha(t)})
        elif c.kind == "deleted":
            if t.is_symlink() or t.is_file():
                rec["deleted"].append({"path": c.path, "mode": stat.S_IMODE(os.lstat(t).st_mode) if not t.is_symlink() else 0})
                t.unlink()
                _prune_empty(t.parent, self.real)
        elif c.kind == "mode":
            st0 = os.lstat(t)
            os.chmod(t, stat.S_IMODE(os.lstat(src).st_mode))
            rec["mode"].append({"path": c.path, "before_mode": stat.S_IMODE(st0.st_mode), "after_mode": stat.S_IMODE(os.lstat(t).st_mode)})
        elif c.kind == "link":
            skipped.append(f"{c.path} (symlink change not applied)")

    def _apply_git(self, jdir: Path, rec: dict) -> None:
        real_git, work_git = self.real / ".git", self.work / ".git"
        if real_git.exists():
            shutil.copytree(real_git, jdir / "git_backup", symlinks=True)
        after = _git_state(self.work)
        if work_git.is_dir():
            tmp = self.real / f".git.sa_new_{uuid.uuid4().hex[:6]}"
            shutil.copytree(work_git, tmp, symlinks=True)
            if real_git.exists():
                shutil.rmtree(real_git)
            os.replace(tmp, real_git)
        elif real_git.exists():
            shutil.rmtree(real_git)
        rec["git"] = {"had_backup": (jdir / "git_backup").exists(), "after_digest": after.get("digest"), "before": self.git0}

    def discard(self) -> None:
        shutil.rmtree(self.work.parent, ignore_errors=True)


# ---------------------------------------------------------------------- helpers
def _walk_one(root: Path, rel: str):
    p = root / rel
    try:
        st = os.lstat(p)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode):
        return ("link", 0, 0, 0, os.readlink(p))
    if stat.S_ISREG(st.st_mode):
        return ("file", st.st_size, st.st_mtime_ns, stat.S_IMODE(st.st_mode), "")
    return None


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.sa_tmp_{uuid.uuid4().hex[:6]}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _prune_empty(d: Path, stop: Path) -> None:
    while d != stop and stop in d.parents:
        try:
            d.rmdir()
        except OSError:
            return
        d = d.parent


def _text_diff(old: Path | None, new: Path) -> str:
    try:
        if new.stat().st_size > MAX_DIFF_BYTES or (old and old.stat().st_size > MAX_DIFF_BYTES):
            return "(large file: diff not shown)"
        nb = new.read_bytes()
        ob = old.read_bytes() if old else b""
        if b"\0" in nb[:4096] or b"\0" in ob[:4096]:
            return "(binary file)"
        a = ob.decode("utf-8", "replace").splitlines(keepends=True)
        b = nb.decode("utf-8", "replace").splitlines(keepends=True)
        return "".join(difflib.unified_diff(a, b, "before", "after", n=2))
    except OSError:
        return ""


def _looks_secret(f: Path) -> bool:
    try:
        head = f.read_bytes()[:4000].decode("utf-8", "ignore")
    except OSError:
        return False
    return "PRIVATE KEY-----" in head or any(k in head for k in ("AKIA", "ghp_", "sk-live", "xoxb-"))


def _journal_root(real: Path) -> Path:
    return state_dir() / "undo" / hashlib.sha1(str(real).encode()).hexdigest()[:12]


def _restore(real: Path, jdir: Path, rec: dict, force: bool = False) -> list[str]:
    """put everything back from the journal. Returns notes (e.g. files kept because the user changed them)."""
    notes: list[str] = []
    files = jdir / "files"
    for a in reversed(rec.get("added", [])):
        t = real / a["path"]
        if t.is_file():
            if not force and _sha(t) != a["sha"]:
                notes.append(f"kept {a['path']}: you changed it after the agent created it")
                continue
            t.unlink()
            _prune_empty(t.parent, real)
    for m in rec.get("modified", []):
        t, bk = real / m["path"], files / m["path"]
        if not bk.exists() and not bk.is_symlink():
            continue
        if t.is_file() and not force and _sha(t) != m["after_sha"]:
            notes.append(f"kept {m['path']}: you changed it after the agent did (the original is in the journal)")
            continue
        _atomic_copy(bk, t)
        os.chmod(t, m["before_mode"])
    for d in rec.get("deleted", []):
        bk, t = files / d["path"], real / d["path"]
        if bk.exists() or bk.is_symlink():
            t.parent.mkdir(parents=True, exist_ok=True)
            if bk.is_symlink():
                if not (t.exists() or t.is_symlink()):
                    os.symlink(os.readlink(bk), t)
            elif not t.exists():
                shutil.copy2(bk, t)
                os.chmod(t, d["mode"])
            else:
                notes.append(f"kept {d['path']}: a new file with that name exists now")
    for m in rec.get("mode", []):
        t = real / m["path"]
        if t.is_file() and (force or stat.S_IMODE(os.lstat(t).st_mode) == m["after_mode"]):
            os.chmod(t, m["before_mode"])
    g = rec.get("git")
    if g and (jdir / "git_backup").exists():
        cur = _git_state(real)
        if force or not cur or cur.get("digest") == g.get("after_digest"):
            shutil.rmtree(real / ".git", ignore_errors=True)
            shutil.copytree(jdir / "git_backup", real / ".git", symlinks=True)
        else:
            notes.append("kept .git: it changed after the agent's apply (the original is in the journal)")
    elif g and g.get("before") == {} and (real / ".git").exists():
        notes.append("the agent created a git repository; it was left in place")
    return notes


def history(real: str | Path) -> list[dict]:
    root = _journal_root(Path(real).resolve())
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            mf = d / "manifest.json"
            if mf.exists():
                try:
                    r = json.loads(mf.read_text())
                    out.append({"id": r["id"], "status": r["status"], "created": r["created"], "task": r.get("task", ""),
                                "files": len(r.get("added", [])) + len(r.get("modified", [])) + len(r.get("deleted", [])) + len(r.get("mode", [])), "git": bool(r.get("git"))})
                except Exception:
                    pass
    return out


def undo(real: str | Path, journal_id: str | None = None, force: bool = False) -> dict:
    """undo the latest applied change (or a given id). Returns {"id", "notes": [...]}."""
    real = Path(real).resolve()
    items = [h for h in history(real) if h["status"] == "applied"]
    if journal_id:
        items = [h for h in items if h["id"] == journal_id]
    if not items:
        raise PreviewError("nothing to undo here" + (f" (no applied change with id {journal_id})" if journal_id else ""))
    jid = items[-1]["id"]
    jdir = _journal_root(real) / jid
    rec = json.loads((jdir / "manifest.json").read_text())
    notes = _restore(real, jdir, rec, force=force)
    rec["status"] = "undone"
    (jdir / "manifest.json").write_text(json.dumps(rec, indent=1))
    return {"id": jid, "notes": notes}


def render(cs: ChangeSet, max_diff_lines: int = 40, show_diffs: bool = True) -> str:
    if not cs:
        return "No changes: the project is exactly as it was."
    n = {k: sum(1 for c in cs.changes if c.kind == k) for k in ("added", "modified", "deleted", "mode", "link")}
    head = ", ".join(f"{v} {k}" for k, v in n.items() if v)
    lines = [f"CHANGES: {head}" + (", git history changed" if cs.git.get("changed") else "")]
    for c in cs.changes:
        sym = {"added": "+", "modified": "~", "deleted": "-", "mode": "%", "link": "@"}[c.kind]
        extra = f"  ({c.detail})" if c.detail else ""
        lines.append(f"  {sym} {c.path}{extra}")
        if c.attention:
            lines.append(f"      LOOK TWICE: {c.attention}")
        if show_diffs and c.diff and c.kind in ("added", "modified"):
            d = c.diff.splitlines()
            keep = [x for x in d if not x.startswith(("---", "+++"))]
            for x in keep[:max_diff_lines]:
                lines.append("      " + x.rstrip("\n"))
            if len(keep) > max_diff_lines:
                lines.append(f"      ... {len(keep) - max_diff_lines} more lines")
    if cs.git.get("changed"):
        a, b = cs.git.get("before") or {}, cs.git.get("after") or {}
        lines.append(f"  git: {a.get('branch', '-')}@{str(a.get('head', ''))[:7]} -> {b.get('branch', '-')}@{str(b.get('head', ''))[:7]}")
        for cm in cs.git.get("new_commits", []):
            lines.append(f"      new commit {cm}")
    lines += [f"  note: {x}" for x in cs.notes]
    return "\n".join(lines)
