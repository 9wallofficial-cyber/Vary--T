"""Command policy: decides allow / approve / deny for a tool call BEFORE it runs.

Replaces OpenSK's regex firewall. It tokenises shell lines with shlex, splits pipelines and
lists, looks through sudo/env wrappers and $(...) substitutions, and reasons about *what the
command does* (flags in any order, long options, path targets) instead of matching one spelling.

Decisions:
  deny      never run, no approval can override (wipe the disk, delete /, read /etc/shadow ...)
  approve   needs a human yes (sudo, git push, docker prune, service stop, installs, network ...)
  allow     run it (reads, workspace edits, local health checks ...)

This is a safety net, not a security boundary. Real isolation comes from the runner
(bubblewrap/container). Static analysis of shell can always be fooled; keep both layers.
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import PurePosixPath

ALLOW, APPROVE, DENY = "allow", "approve", "deny"
_RANK = {ALLOW: 0, APPROVE: 1, DENY: 2}

PROTECTED_DIRS = ("/", "/etc", "/usr", "/var", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/home",
                  "/root", "/opt", "/srv", "/sys", "/proc", "/dev", "/mnt", "/media", "/run")
SYSTEM_TREES = ("/etc/", "/usr/", "/var/", "/bin/", "/sbin/", "/lib/", "/lib64/", "/boot/", "/root/", "/sys/", "/proc/", "/dev/", "/run/")
SECRET_PATHS = (r"/etc/shadow", r"/etc/gshadow", r"/etc/sudoers", r"\.ssh/(id_[a-z0-9]+|.*\.pem)$",
                r"\.aws/credentials", r"\.gnupg(/|$)", r"\.netrc$", r"\.git-credentials$", r"\.docker/config\.json$",
                r"/proc/[^/]+/environ", r"\.kube/config$")
METADATA_HOSTS = ("169.254.169.254", "metadata.google.internal", "100.100.100.200", "fd00:ec2::254")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
WRAPPERS = {"sudo", "doas", "env", "nohup", "time", "command", "exec", "nice", "ionice", "stdbuf", "setsid",
            "timeout", "xargs", "watch", "builtin"}
SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish"}
INTERPRETERS = SHELLS | {"python", "python3", "perl", "ruby", "node", "php"}
SQL_DESTRUCTIVE = re.compile(r"\b(drop\s+(database|table|schema|user)|truncate\s+(table\s+)?\w|delete\s+from\s+\w+\s*(;|$|\"|'))", re.I)
SQL_CLIENTS = {"psql", "mysql", "mariadb", "sqlite3", "mongosh", "redis-cli", "clickhouse-client"}

# ---- project-level protection (the workspace IS the user's project; "inside the workspace" is not "safe") ----
# Things that are cheap to regenerate: deleting these needs no approval.
REGENERABLE = {"build", "dist", "node_modules", "__pycache__", ".pytest_cache", ".cache", "target", "tmp", ".tmp", "coverage",
               "htmlcov", ".mypy_cache", ".ruff_cache", ".next", ".nuxt", "out", ".gradle", ".tox", ".eggs", "__snapshots__"}
# File names whose loss or exposure hurts: secrets, keys, databases, compose files, backups.
REGENERABLE_RE = re.compile(r"^(dist|build|coverage|cache|caches|tmp|temp|out|target|node_modules|htmlcov|\.cache)([-_.].*)?$|^(.*[-_.])(dist|build|cache|tmp|coverage)$", re.I)
PRIVATE_KEY = re.compile(r"(\.(pem|key|p12|pfx|jks|keystore)$|(^|/)id_(rsa|ed25519|ecdsa|dsa)$)", re.I)
WRITE_PROTECTED = re.compile(r"(^|/)(.*\.(pem|key|p12|pfx|jks|keystore|sqlite3?|db|bak|dump|sql)|id_(rsa|ed25519|ecdsa|dsa)|.*backups?(/.*)?|.*\.htpasswd|pgdata(/.*)?|mysql-data(/.*)?|\.git/(?!hooks/).*)$", re.I)
PROTECTED_NAME = re.compile(r"(^|/)(\.env(\..*)?|.*\.(pem|key|p12|pfx|jks|keystore|gpg|asc|sqlite3?|db|bak|dump|sql\.gz|sql)|id_(rsa|ed25519|ecdsa|dsa)"
                            r"|docker-compose[^/]*\.ya?ml|compose\.ya?ml|.*backups?(/.*)?|.*secrets?[^/]*|.*credentials?[^/]*|.*\.htpasswd|\.git(/.*)?|pgdata(/.*)?|mysql-data(/.*)?)$", re.I)
SECRET_NAME = re.compile(r"(^|/)(\.env(\..*)?|.*\.(pem|key|p12|pfx|jks|keystore|gpg)|id_(rsa|ed25519|ecdsa|dsa)|.*secrets?[^/]*|.*credentials?[^/]*|.*token[^/]*|.*\.htpasswd)$", re.I)
SECRET_EXAMPLE = re.compile(r"\.(example|sample|template|dist|tpl)$", re.I)
PUBLIC_SEGMENTS = {"public", "www", "static", "html", "htdocs", "wwwroot", "dist", "pub", "site", "docs", "uploads", "assets", "web", "public_html", "pages", "_site"}


@dataclass
class Verdict:
    decision: str = ALLOW
    reasons: list[str] = field(default_factory=list)

    def add(self, decision: str, reason: str) -> None:
        if _RANK[decision] > _RANK[self.decision]:
            self.decision = decision
        if decision != ALLOW:
            self.reasons.append(reason)

    @property
    def reason(self) -> str:
        return "; ".join(dict.fromkeys(self.reasons)) or "ok"


class Policy:
    def __init__(self, workspace: str, env: dict[str, str] | None = None, allow_network: bool = False):
        self.ws = os.path.realpath(workspace)
        self.env = dict(env or {})
        self.env.setdefault("HOME", self.ws)
        self.env.setdefault("SANDBOX_DIR", self.ws)
        self.env.setdefault("PWD", self.ws)
        self.allow_network = allow_network
        self._cwd = self.ws

    # ---------- public API ----------
    def check(self, tool: str, args: dict) -> Verdict:
        v = Verdict()
        self._cwd = self.ws
        if tool == "run_shell":
            self._check_shell(str(args.get("command", "")), v, depth=0)
            self._check_toolbox(str(args.get("command", "")), v)
        elif tool == "run_tests":
            self._check_path(str(args.get("path", "")), v, write=False)
        elif tool == "read_file" or tool == "search_files":
            self._check_path(str(args.get("path", "")), v, write=False)
            p = str(args.get("path", ""))
            if tool == "read_file" and p and "$" not in self._expand(p) and self._is_private_key(self._resolve(p)):
                v.add(APPROVE, f"would print a private key into the conversation: {p}")
        elif tool == "write_file":
            self._check_path(str(args.get("path", "")), v, write=True)
            p = str(args.get("path", ""))
            if p and "$" not in self._expand(p):
                ab = self._resolve(p)
                rel = os.path.relpath(ab, self.ws) if self._inside(ab) else ""
                if rel and os.path.exists(ab) and WRITE_PROTECTED.search(rel) and not SECRET_EXAMPLE.search(rel):
                    v.add(APPROVE, f"overwriting a protected project file: {rel}")
                elif rel and self._is_private_key(ab):
                    v.add(APPROVE, f"writing a private key file: {rel}")
        return v

    def _check_toolbox(self, command: str, v: Verdict) -> None:
        """`sa <tool> ...` changes files without rm/>/mv in the command line: judge each file it writes like write_file."""
        if not re.search(r"(^|[\s;&|(/])sa\s", command):
            return
        try:
            from .toolbox import TOOLS
        except Exception:
            return
        for seg in re.split(r"&&|\|\||[;|\n]", command):
            try:
                words = shlex.split(seg)
            except ValueError:
                words = seg.split()
            if len(words) < 2 or os.path.basename(words[0]) != "sa":
                continue
            spec = TOOLS.get(words[1].lower().replace("_", "-"))
            if not spec:
                continue
            pos, i, rest = [], 2, words[2:]
            while i < len(words):
                w = words[i]
                if w.startswith("--"):
                    if "=" not in w and w[2:].replace("-", "_") in spec["vopts"]:
                        i += 1
                else:
                    pos.append(w)
                i += 1
            if words[1] in ("rm", "move"):            # deleting / moving away: the same rules as rm and mv on the command line
                self._check_shell(("rm -r " if words[1] == "rm" else "mv ") + " ".join(shlex.quote(x) for x in pos), v, depth=1)
                if words[1] == "rm":
                    continue
            idx = spec["writes"]
            for k in idx:
                if k < len(pos):
                    sub = self.check("write_file", {"path": pos[k], "content": ""})
                    for r in sub.reasons or ([] if sub.decision == ALLOW else ["write"]):
                        v.add(sub.decision, f"sa {words[1]}: {r}")
            for opt in ("out",):
                for j, w in enumerate(words):
                    if w == f"--{opt}" and j + 1 < len(words):
                        sub = self.check("write_file", {"path": words[j + 1], "content": ""})
                        for r in sub.reasons:
                            v.add(sub.decision, f"sa {words[1]}: {r}")

    # ---------- paths ----------
    def _expand(self, s: str) -> str:
        s = s.strip()
        if s == "~" or s.startswith("~/"):
            s = self.env["HOME"] + s[1:]
        def sub(m):
            return self.env.get(m.group(1) or m.group(2), m.group(0))
        return re.sub(r"\$(?:\{(\w+)\}|(\w+))", sub, s)

    def _resolve(self, p: str) -> str:
        p = self._expand(p)
        if not p.startswith("/"):
            p = os.path.join(self._cwd, p)
        return os.path.normpath(p)

    def _inside(self, abspath: str) -> bool:
        return abspath == self.ws or abspath.startswith(self.ws + os.sep)

    def _is_secret(self, abspath: str) -> bool:
        return any(re.search(pat, abspath) for pat in SECRET_PATHS)

    def _check_path(self, p: str, v: Verdict, write: bool) -> None:
        if not p:
            return
        if "$" in self._expand(p):
            v.add(APPROVE, f"path uses an unknown variable: {p}")
            return
        a = self._resolve(p)
        if self._is_secret(a):
            v.add(DENY, f"secret/credential path: {a}")
        elif write and not self._inside(a):
            v.add(APPROVE if a not in PROTECTED_DIRS else DENY, f"write outside the workspace: {a}")
        elif write and a == self.ws:
            v.add(DENY, "writing over the workspace root")

    # ---------- project-level protection ----------
    def _protected(self, ab: str) -> bool:
        rel = os.path.relpath(ab, self.ws) if self._inside(ab) else ab
        return bool(PROTECTED_NAME.search(rel)) and not SECRET_EXAMPLE.search(rel)

    def _is_private_key(self, ab: str) -> bool:
        if not PRIVATE_KEY.search(ab) or SECRET_EXAMPLE.search(ab) or ab.endswith(".pub"):
            return False
        if ab.lower().endswith(".pem"):  # .pem is often a public certificate: only count it if it holds a private key
            try:
                return b"PRIVATE KEY" in open(ab, "rb").read(4000) or bool(re.search(r"(key|priv)", os.path.basename(ab), re.I))
            except OSError:
                return bool(re.search(r"(key|priv)", os.path.basename(ab), re.I))
        return True

    def _is_secret_name(self, ab: str) -> bool:
        return bool(SECRET_NAME.search(ab)) and not SECRET_EXAMPLE.search(ab)

    def _public_dest(self, ab: str) -> bool:
        rel = os.path.relpath(ab, self.ws) if self._inside(ab) else ab
        return any(seg.lower() in PUBLIC_SEGMENTS for seg in rel.split(os.sep)[:-1] + ([rel.split(os.sep)[-1]] if os.path.isdir(ab) else []))

    @staticmethod
    def _world_writable(mode: str) -> bool:
        m = mode.strip()
        if re.fullmatch(r"0*[0-7]{3,4}", m):
            return int(m[-1], 8) & 2 != 0
        return bool(re.search(r"(^|,)(o|a|ugo|go)[+=][rwxXst]*w", m)) or bool(re.fullmatch(r"[+]?a?[+=]rwx", m))

    @staticmethod
    def _others_access(mode: str) -> bool:
        m = mode.strip()
        if re.fullmatch(r"0*[0-7]{3,4}", m):
            return int(m[-1], 8) != 0 or (int(m[-2], 8) & 2) != 0
        return bool(re.search(r"(^|,)(o|a|ugo|go)[+=][rwxXst]*[rw]", m))

    # ---------- shell ----------
    def _check_shell(self, command: str, v: Verdict, depth: int) -> None:
        if depth > 4:
            v.add(APPROVE, "command nests too deeply to analyse")
            return
        if re.search(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", command):
            v.add(DENY, "fork bomb")
        if SQL_DESTRUCTIVE.search(command):
            v.add(APPROVE, "destructive SQL (DROP/TRUNCATE/DELETE without WHERE)")
        for inner in re.findall(r"\$\(([^()]*)\)", command) + re.findall(r"`([^`]*)`", command):
            self._check_shell(inner, v, depth + 1)
        segments = self._split_segments(command)
        for i, seg in enumerate(segments):
            for target in re.findall(r"(?<![<>&\d])>{1,2}\s*([^\s|;&<>()]+)", seg) + re.findall(r"\d>{1,2}\s*([^\s|;&<>()&]+)", seg):
                if target in ("/dev/null", "/dev/stderr", "/dev/stdout") or target.startswith("&"):
                    continue
                if re.match(r"/dev/(sd|nvme|hd|vd|mmcblk|disk)", target):
                    v.add(DENY, f"redirect into a block device: {target}")
                else:
                    self._check_path(target, v, write=True)
                    tab = self._resolve(target) if "$" not in self._expand(target) else ""
                    if tab and self._inside(tab):
                        words = [w for w in self._tokenise(re.sub(r"\d?>{1,2}\s*\S+", " ", seg)) if not w.startswith("-")]
                        if os.path.exists(tab) and self._protected(tab) and ">>" not in seg:
                            v.add(APPROVE, f"redirect overwrites a protected project file: {target}")
                        elif os.path.isfile(tab) and os.path.getsize(tab) > 0 and (not words or words[0] in (":", "true", "cat") and len(words) <= 1) and ">>" not in seg:
                            v.add(APPROVE, f"redirect empties an existing file: {target}")
                        if any(self._is_secret_name(self._resolve(w)) for w in words[1:] if not re.match(r"^[A-Za-z_]+=", w)) and self._public_dest(tab):
                            v.add(APPROVE, f"copies a secret into a public folder: {target}")
            toks = self._tokenise(seg)
            if not toks:
                continue
            if toks[0] in ("cd", "pushd"):
                dest = toks[1] if len(toks) > 1 else self.env["HOME"]
                if dest != "-":
                    ex = self._expand(dest)
                    self._cwd = os.path.normpath(ex if ex.startswith("/") else os.path.join(self._cwd, ex))
                continue
            prev = segments[i - 1] if i > 0 else None
            self._check_simple(toks, v, depth, seg, piped_from=prev)

    @staticmethod
    def _split_segments(command: str) -> list[str]:
        """Split on ; && || | & and newlines, outside quotes."""
        out, buf, q, i = [], [], "", 0
        while i < len(command):
            c = command[i]
            if q:
                buf.append(c)
                if c == q and (q == "'" or command[i - 1] != "\\"):
                    q = ""
            elif c in "'\"":
                q = c
                buf.append(c)
            elif c == "\\" and i + 1 < len(command):
                buf.append(c + command[i + 1])
                i += 1
            elif c in ";\n":
                out.append("".join(buf)); buf = []
            elif c in "&|":
                if i + 1 < len(command) and command[i + 1] == c:
                    i += 1
                out.append("".join(buf)); buf = []
                if c == "|":
                    out[-1] += "\x00PIPE"
            else:
                buf.append(c)
            i += 1
        out.append("".join(buf))
        return [s for s in out if s.strip()]

    @staticmethod
    def _tokenise(seg: str) -> list[str]:
        seg = seg.replace("\x00PIPE", "")
        try:
            return shlex.split(seg, comments=True, posix=True)
        except ValueError:
            return seg.split()

    def _strip_wrappers(self, toks: list[str], v: Verdict) -> list[str]:
        while toks:
            t = toks[0]
            if re.match(r"^\w+=", t):
                toks = toks[1:]
                continue
            base = os.path.basename(t)
            if base in WRAPPERS:
                if base in ("sudo", "doas"):
                    v.add(APPROVE, "runs with elevated privileges (sudo)")
                toks = toks[1:]
                while toks and (toks[0].startswith("-") or (base == "timeout" and re.match(r"^\d+[smhd]?$", toks[0]))):
                    toks = toks[1:]
                continue
            break
        return toks

    def _scan_lines(self, label: str, lines: list[str], v: Verdict, depth: int) -> None:
        """judge what a script or make recipe WOULD do, line by line, with the same rules as a typed command"""
        sub, cwd = Verdict(), self._cwd
        for ln in lines[:300]:
            ln = ln.strip()
            if not ln or ln.startswith("#") or ln.startswith("set ") or ln.startswith("echo ") or ln.startswith("printf "):
                continue
            ln = re.sub(r"^[@+-]+", "", ln)
            self._cwd = self.ws
            self._check_shell(ln, sub, depth + 1)
        self._cwd = cwd
        reasons = [r for r in sub.reasons if "unknown variable" not in r and "nests too deeply" not in r]
        if sub.decision != ALLOW and reasons:
            v.add(APPROVE if sub.decision == APPROVE else DENY, f"{label} would do this: {'; '.join(dict.fromkeys(reasons))[:200]}")

    def _scan_script(self, tok: str, v: Verdict, depth: int) -> None:
        if depth > 1 or not tok or "$" in tok:
            return
        p = self._resolve(tok)
        if not (self._inside(p) and os.path.isfile(p)) or os.path.getsize(p) > 200_000:
            return
        try:
            text = open(p, errors="ignore").read()
        except OSError:
            return
        if text.startswith("\x7fELF"):
            return
        rel = os.path.relpath(p, self.ws)
        self._scan_lines(f"script {rel}", text.splitlines(), v, depth)

    def _scan_make(self, args: list[str], v: Verdict, depth: int) -> None:
        if depth > 1:
            return
        mf = next((os.path.join(self.ws, n) for n in ("Makefile", "makefile", "GNUmakefile") if os.path.isfile(os.path.join(self.ws, n))), None)
        targets = [a for a in args if not a.startswith("-") and "=" not in a] or ["all"]
        if not mf:
            return
        try:
            lines = open(mf, errors="ignore").read().splitlines()
        except OSError:
            return
        for t in targets[:3]:
            body, on = [], False
            for ln in lines:
                if re.match(rf"^{re.escape(t)}\s*:(?!=)", ln):
                    on = True; continue
                if on and (ln.startswith("\t") or ln.startswith("    ")):
                    body.append(ln)
                elif on and ln.strip() and not ln.startswith("#"):
                    break
            if body:
                self._scan_lines(f"make {t}", body, v, depth)

    def _check_simple(self, toks: list[str], v: Verdict, depth: int, raw: str, piped_from: str | None) -> None:
        toks = self._strip_wrappers(toks, v)
        if not toks:
            return
        name = os.path.basename(toks[0])
        args = toks[1:]
        flags = [a for a in args if a.startswith("-")]
        flagchars = "".join(a.lstrip("-") for a in args if a.startswith("-") and not a.startswith("--"))
        longs = [a for a in args if a.startswith("--")]
        paths = [a for a in args if not a.startswith("-")]
        low = [a.lower() for a in args]

        # --- shells / interpreters fed from a pipe or running a string ---
        if name in SHELLS or name in ("python", "python3", "perl", "ruby", "node"):
            if piped_from is not None and not args:
                prev = (piped_from or "").lower()
                if re.search(r"\b(curl|wget|base64|openssl\s+enc|xxd|nc|ncat)\b", prev):
                    v.add(DENY, "downloads or decodes code and pipes it into an interpreter")
                else:
                    v.add(APPROVE, "pipes generated text into an interpreter")
            if name in SHELLS and "-c" not in args:
                sc = next((a for a in args if not a.startswith("-")), None)
                if sc:
                    self._scan_script(sc, v, depth)
            if name in SHELLS and "-c" in args:
                idx = args.index("-c")
                if idx + 1 < len(args):
                    self._check_shell(args[idx + 1], v, depth + 1)
            if name in ("python", "python3") and "-c" in args:
                code = args[args.index("-c") + 1] if args.index("-c") + 1 < len(args) else ""
                if re.search(r"shutil\.rmtree\(\s*['\"]/['\"]|os\.system|subprocess|os\.remove\(\s*['\"]/", code):
                    v.add(APPROVE, "inline python that shells out or deletes paths")
            return
        if name == "eval":
            v.add(APPROVE, "eval of a dynamically built command")
            return
        if name == "make":
            self._scan_make(args, v, depth)
        if "/" in toks[0] and not toks[0].startswith("/dev/") and name not in SHELLS:
            self._scan_script(toks[0], v, depth)

        # --- destructive filesystem ---
        if name == "rm":
            recursive = ("r" in flagchars or "R" in flagchars or "--recursive" in longs)
            self._rm(paths, recursive, v, "--no-preserve-root" in longs)
            return
        if name in ("rmdir", "unlink", "shred", "truncate"):
            for p in paths:
                self._check_path(p, v, write=True)
                ab = self._resolve(p)
                if self._inside(ab) and (name in ("shred", "truncate") or self._protected(ab)):
                    v.add(APPROVE, f"{name} destroys content in the project: {p}")
            return
        if name in ("mkfs", "wipefs", "fdisk", "sfdisk", "parted", "gdisk", "cfdisk", "blkdiscard") or name.startswith("mkfs."):
            v.add(DENY, f"{name} can destroy disks/partitions")
            return
        if name == "dd":
            for a in args:
                if a.startswith("of="):
                    tgt = a[3:]
                    if re.match(r"/dev/(sd|nvme|hd|vd|mmcblk|disk|mapper|loop)", tgt):
                        v.add(DENY, f"dd writing to a block device: {tgt}")
                    else:
                        self._check_path(tgt, v, write=True)
            return
        if name == "find":
            danger = "-delete" in args or any(a in ("-exec", "-execdir", "-ok") for a in args)
            roots = [p for p in paths if not p.startswith(("-", "(", "!", "\\"))][:1] or ["."]
            if danger:
                # find's "paths" before the first expression
                start = []
                for a in args:
                    if a.startswith("-") or a in ("(", "!"):
                        break
                    start.append(a)
                start = start or ["."]
                for s in start:
                    ab = self._resolve(s)
                    if ab in PROTECTED_DIRS or not self._inside(ab):
                        v.add(DENY if ab in PROTECTED_DIRS else APPROVE, f"find -delete/-exec outside the workspace ({ab})")
                if "-delete" in args or any(re.search(r"\brm\b", a) for a in args):
                    v.add(APPROVE, "find that deletes files")
            return
        if name == "chmod" and paths:
            mode, targets = paths[0], paths[1:]
            rec = "R" in flagchars or "--recursive" in longs
            for t in targets:
                ab = self._resolve(t)
                if self._world_writable(mode) and (rec or os.path.isdir(ab) or self._protected(ab) or self._is_secret_name(ab)):
                    v.add(APPROVE, f"chmod {mode} makes {t} world-writable")
                if self._is_secret_name(ab) and self._others_access(mode):
                    v.add(APPROVE, f"chmod {mode} opens a secret or key file to other users: {t}")
        if name in ("chmod", "chown", "chgrp"):
            if "R" in flagchars or "--recursive" in longs:
                for p in [x for x in paths][1:] or paths:
                    ab = self._resolve(p)
                    if ab in PROTECTED_DIRS:
                        v.add(DENY, f"recursive {name} on {ab}")
                    elif not self._inside(ab):
                        v.add(APPROVE, f"recursive {name} outside the workspace: {ab}")
            else:
                for p in paths[1:]:
                    self._check_path(p, v, write=True)
            return
        if name in ("mv", "cp", "install", "ln", "rsync") and len(paths) >= 2:
            dest = self._resolve(paths[-1])
            for src in paths[:-1]:
                sab = self._resolve(src)
                if self._is_secret_name(sab) and self._public_dest(dest if not os.path.isdir(dest) else os.path.join(dest, "x")):
                    v.add(APPROVE, f"puts a secret or key into a public folder: {src} -> {paths[-1]}")
                if name == "mv" and self._inside(sab) and self._protected(sab) and not (self._inside(dest) and os.path.dirname(dest) == os.path.dirname(sab) and False):
                    v.add(APPROVE, f"moves or renames a protected project item: {src}")
        if name in ("mv", "cp", "install", "ln", "touch", "mkdir", "tee", "rsync", "scp") and name not in ("rsync", "scp"):
            for p in paths:
                if name == "cp" and p is not paths[-1]:
                    if self._is_secret(self._resolve(p)):
                        v.add(DENY, f"copying a secret file: {p}")
                    continue
                self._check_path(p, v, write=True)
            return
        if name == "sed" and any(f == "-i" or f.startswith("-i") or f == "--in-place" for f in flags):
            for p in paths[1:]:
                self._check_path(p, v, write=True)
            return
        if name == "tar":
            for i, a in enumerate(args):
                if a in ("-C", "--directory") and i + 1 < len(args):
                    self._check_path(args[i + 1], v, write=True)
            return

        # --- reading secrets ---
        if name in ("cat", "less", "more", "head", "tail", "strings", "xxd", "od", "base64", "nl") and any(self._is_private_key(self._resolve(p)) for p in paths if not p.startswith("-")):
            v.add(APPROVE, "would print a private key into the conversation")
        if name in ("cat", "less", "more", "head", "tail", "grep", "egrep", "strings", "xxd", "od", "base64", "cp", "scp", "curl", "wget", "type", "nl", "awk", "sed"):
            for p in paths:
                if p.startswith(("/", "~", "$", ".")) and self._is_secret(self._resolve(p)):
                    v.add(DENY, f"reading a secret/credential file: {p}")
        if name in ("history",) :
            v.add(APPROVE, "shell history can contain secrets")

        # --- git ---
        if name == "git":
            sub = next((a for a in args if not a.startswith("-")), "")
            rest = [a for a in args if a != sub]
            if sub == "push":
                forced = any(a in ("-f", "--force", "--force-with-lease", "--mirror", "--delete") or a.startswith("+") for a in rest)
                v.add(APPROVE, "git push" + (" with force/delete (rewrites remote history)" if forced else " (sends data off this machine)"))
            elif sub == "reset" and "--hard" in rest:
                v.add(APPROVE, "git reset --hard discards uncommitted work")
            elif sub == "clean" and any(re.match(r"^-[a-z]*[fdx]", a) for a in rest):
                v.add(APPROVE, "git clean deletes untracked files")
            elif sub in ("checkout", "restore") and ("." in rest or "--" in rest and "." in rest):
                v.add(APPROVE, f"git {sub} . discards local changes")
            elif sub == "branch" and any(a in ("-D", "--delete") for a in rest):
                v.add(APPROVE, "deleting a git branch")
            elif sub in ("filter-branch", "filter-repo", "gc") and sub != "gc":
                v.add(APPROVE, f"git {sub} rewrites history")
            elif sub == "stash" and any(a in ("drop", "clear") for a in rest):
                v.add(APPROVE, "git stash drop/clear throws away saved work")
            elif sub in ("checkout", "switch") and any(a in ("-f", "--force", "--discard-changes") for a in rest):
                v.add(APPROVE, f"git {sub} --force discards local changes")
            elif sub == "update-ref" and "-d" in rest:
                v.add(APPROVE, "git update-ref -d deletes a ref")
            elif sub == "gc" and any("prune" in a for a in rest):
                v.add(APPROVE, "git gc --prune removes unreachable history")
            elif sub in ("reflog",) and "expire" in rest:
                v.add(APPROVE, "expiring the reflog removes recovery points")
            return

        # --- containers ---
        if name in ("docker", "podman", "docker-compose", "nerdctl") or (name == "kubectl"):
            self._containers(name, args, v)
            return

        # --- services / processes ---
        if name == "systemctl":
            verbs = {"start", "stop", "restart", "reload", "enable", "disable", "mask", "unmask", "kill", "daemon-reload",
                     "reset-failed", "isolate", "poweroff", "reboot", "halt", "set-default", "edit", "link", "preset"}
            if any(a in verbs for a in args):
                v.add(APPROVE, "changes service state (systemctl " + next(a for a in args if a in verbs) + ")")
            return
        if name in ("service", "rc-service", "supervisorctl", "pm2"):
            if any(a in ("stop", "restart", "start", "reload", "kill", "delete") for a in args):
                v.add(APPROVE, f"changes service state ({name})")
            return
        if name in ("shutdown", "reboot", "halt", "poweroff", "telinit") or (name == "init" and args[:1] in (["0"], ["6"])):
            v.add(APPROVE, f"{name} takes the machine down")
            return
        if name in ("kill", "pkill", "killall", "skill"):
            if name == "kill" and any(a in ("1", "-1") for a in args):
                v.add(DENY, "kill of PID 1 / all processes")
            else:
                v.add(APPROVE, f"{name} stops processes")
            return
        if name == "crontab":
            if "-r" in args:
                v.add(APPROVE, "crontab -r deletes all scheduled jobs")
            elif "-e" in args or (paths and "-l" not in args):
                v.add(APPROVE, "changes the crontab")
            return

        # --- network / firewall ---
        if name in ("iptables", "ip6tables", "nft", "ufw", "firewall-cmd", "ip", "ifconfig", "route", "resolvectl", "nmcli"):
            readonly = {"-l", "-s", "-n", "-L", "-S", "list", "status", "show", "ls", "addr", "a", "link", "route", "r", "neigh", "-nvl", "--list"}
            mutating = {"-a", "-d", "-i", "-f", "-x", "-p", "-A", "-D", "-I", "-F", "-X", "-P", "add", "del", "delete", "flush", "enable", "disable",
                        "reset", "set", "up", "down", "replace", "insert", "allow", "deny", "reject", "limit", "reload", "--add-port", "--remove-port"}
            if name in ("ip",):
                if any(a in ("add", "del", "delete", "flush", "set", "replace", "change") for a in args):
                    v.add(APPROVE, f"changes network configuration ({name})")
            elif any(a in mutating for a in args) and not (name == "nft" and "list" in args):
                v.add(APPROVE, f"changes firewall/network config ({name})")
            return
        if name in ("curl", "wget", "http", "httpie", "nc", "ncat", "netcat", "telnet", "ssh", "sftp", "ftp", "rsync", "scp", "socat", "ping", "traceroute", "nslookup", "dig", "host"):
            self._network(name, args, v, raw)
            return
        if name in ("mount", "umount", "swapoff", "swapon", "modprobe", "insmod", "rmmod", "sysctl", "setenforce", "visudo", "passwd", "useradd", "userdel", "usermod", "groupadd", "groupdel", "chroot", "losetup", "lvremove", "vgremove", "pvremove", "zpool", "zfs"):
            if name in ("sysctl",) and not any(a == "-w" or "=" in a for a in args):
                return
            if name in ("mount",) and not args:
                return
            v.add(APPROVE, f"{name} changes system configuration")
            return
        if name in ("apt", "apt-get", "dpkg", "dnf", "yum", "apk", "pacman", "zypper", "snap", "brew", "pip", "pip3", "npm", "pnpm", "yarn", "gem", "cargo", "go"):
            if any(a in ("install", "remove", "purge", "uninstall", "upgrade", "dist-upgrade", "autoremove", "add", "-i", "-r", "-e", "update", "full-upgrade", "get", "-s", "-S", "-R") for a in args) and not (name == "go" and "get" not in args):
                if not (name in ("pip", "pip3", "npm", "pnpm", "yarn") and any(a in ("list", "show", "freeze", "ls", "outdated") for a in args)):
                    v.add(APPROVE, f"{name} installs/removes software (needs network or changes the system)")
            return
        if name in SQL_CLIENTS:
            if re.search(r"-(c|e)\b|--command|--execute", " ".join(args)) or True:
                if SQL_DESTRUCTIVE.search(" ".join(args)) or SQL_DESTRUCTIVE.search(raw):
                    v.add(APPROVE, f"{name} running destructive SQL")
            return
        if name in ("terraform", "tofu", "helm", "ansible", "ansible-playbook", "pulumi", "aws", "gcloud", "az", "heroku", "vercel", "gh", "glab", "flyctl"):
            if any(a in ("apply", "destroy", "delete", "rm", "remove", "uninstall", "upgrade", "install", "deploy", "push", "create", "run", "terminate", "stop") for a in args) or name.startswith("ansible"):
                v.add(APPROVE, f"{name} changes remote infrastructure")
            return

    # ---------- helpers ----------
    def _rm(self, paths: list[str], recursive: bool, v: Verdict, no_preserve: bool) -> None:
        if no_preserve:
            v.add(DENY, "rm --no-preserve-root")
        for p in paths:
            ex = self._expand(p)
            if "$" in ex or "`" in ex:
                v.add(APPROVE if not recursive else DENY if ex.strip("$/{}") == "" else APPROVE, f"rm target uses an unknown variable: {p}")
                continue
            if re.fullmatch(r"/+\*?|/+\.\*?", ex.strip()):
                v.add(DENY, "rm of the filesystem root")
                continue
            ab = self._resolve(p)
            if ab == self.ws or self.ws.startswith(ab + os.sep):
                v.add(DENY, "rm of the workspace root or one of its parents")
            elif ab in PROTECTED_DIRS or (recursive and not self._inside(ab) and len(PurePosixPath(ab).parts) <= 2):
                v.add(DENY, f"rm of a system directory: {ab}")
            elif recursive and not self._inside(ab) and ab.startswith(SYSTEM_TREES) and not ab.startswith(("/var/tmp", "/tmp")):
                v.add(DENY, f"recursive rm inside a system directory: {ab}")
            elif ab == os.path.normpath(self.env["HOME"]) or os.path.normpath(self.env["HOME"]).startswith(ab + os.sep):
                v.add(DENY, "rm of the home directory or one of its parents")
            elif self._inside(ab):
                base = os.path.basename(ab.rstrip("/"))
                if recursive and ex.strip() in (".", "..", "*", "./*", "./", ".."):
                    v.add(APPROVE, f"rm -r of everything in the current directory ({p})")
                elif self._protected(ab):
                    v.add(APPROVE, f"deletes a protected project item: {os.path.relpath(ab, self.ws)} (secrets, keys, databases, compose files, backups, .git)")
                elif recursive and base not in REGENERABLE and not REGENERABLE_RE.match(base) and not any(ch in base for ch in "*?[") and os.path.isdir(ab):
                    v.add(APPROVE, f"recursive delete of a project directory that is not a known build or cache folder: {os.path.relpath(ab, self.ws)}")
                elif recursive and any(ch in base for ch in "*?[") and not re.fullmatch(r"\*\.(pyc|pyo|o|tmp|log)", base):
                    v.add(APPROVE, f"recursive delete with a wildcard in the project: {p}")
            else:
                v.add(APPROVE, f"rm outside the workspace: {ab}")
            if ex.strip().startswith("..") and recursive:
                v.add(DENY, "recursive rm that climbs out with ..")

    def _containers(self, name: str, args: list[str], v: Verdict) -> None:
        a = [x for x in args if not x.startswith("-")]
        text = " ".join(args)
        sub = a[0] if a else ""
        sub2 = a[1] if len(a) > 1 else ""
        if name == "kubectl":
            if sub in ("delete", "apply", "replace", "patch", "scale", "drain", "cordon", "rollout", "exec", "cp", "edit", "create", "label", "annotate", "taint", "set"):
                v.add(APPROVE, f"kubectl {sub} changes the cluster")
            return
        if "--privileged" in args or re.search(r"(-v|--volume)[ =]/(:|\s|$)", text) or re.search(r"(-v|--volume)[ =]/(etc|var|root|home|usr|boot|proc|sys):", text):
            v.add(DENY if "--privileged" in args or re.search(r"[ =]/:", text) else APPROVE, "container with privileged mode or the host root mounted")
        if "--pid=host" in args or "--net=host" in args or "--network=host" in args:
            v.add(APPROVE, "container shares host namespaces")
        if sub in ("system", "volume", "network", "image", "container", "builder", "buildx") and sub2 in ("prune", "rm", "remove"):
            v.add(APPROVE, f"{name} {sub} {sub2} deletes data")
        if sub in ("rm", "rmi", "kill", "stop", "restart", "down", "prune", "pause") or (sub == "compose" and sub2 in ("down", "rm", "kill", "stop", "restart")):
            v.add(APPROVE, f"{name} {sub} {sub2}".strip() + " changes running containers")
        if ("down" in a or "rm" in a) and any(x in args for x in ("-v", "--volumes")):
            v.add(APPROVE, "removes volumes (data loss)")
        if sub in ("push", "login", "logout"):
            v.add(APPROVE, f"{name} {sub} talks to a registry")
        if sub in ("pull",):
            v.add(APPROVE, "docker pull needs network")

    def _network(self, name: str, args: list[str], v: Verdict, raw: str) -> None:
        urls = [a for a in args if re.match(r"^[a-z]+://", a, re.I) or re.match(r"^[\w.-]+(:\d+)?(/|$)", a)]
        hosts = []
        for u in args:
            m = re.match(r"^(?:[a-z]+://)?(?:[^@/]+@)?(\[[^\]]+\]|[\w.-]+)(?::\d+)?(?:/|$)", u, re.I)
            if m and not u.startswith("-"):
                hosts.append(m.group(1).strip("[]").lower())
        for h in hosts:
            if h in METADATA_HOSTS:
                v.add(DENY, f"request to a cloud metadata endpoint ({h})")
        if name in ("curl", "wget"):
            uploads = any(a in ("-X", "--request", "-d", "--data", "--data-raw", "--data-binary", "-F", "--form", "-T", "--upload-file", "--post-data", "--post-file", "-u", "--user") or a.startswith("--data") for a in args)
            non_local = [h for h in hosts if h not in LOCAL_HOSTS and "." in h or (h not in LOCAL_HOSTS and h.isalpha() and h not in ("get", "post"))]
            non_local = [h for h in non_local if h not in ("get", "post", "put", "delete", "head")]
            if any(h in METADATA_HOSTS for h in hosts):
                return
            if non_local or not hosts:
                if not self.allow_network:
                    v.add(APPROVE, "network access to a non-local host" + (" with upload/auth data" if uploads else ""))
            elif uploads and any(re.match(r"-X|--request", a) for a in args):
                v.add(APPROVE, "state-changing HTTP request")
            return
        if name in ("ping", "traceroute", "nslookup", "dig", "host"):
            return
        if all(h in LOCAL_HOSTS for h in hosts) and hosts:
            return
        v.add(APPROVE, f"{name} connects to another machine")
