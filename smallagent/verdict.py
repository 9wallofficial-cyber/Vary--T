"""Grounded verdict: BEFORE the agent acts, answer "can I do this here?" from evidence, not from imagination.

It reads the request, lists what the request really needs (tools, network, root, a clear target, safe commands), checks each
need against THIS machine and THIS project, and gives one of five answers:

  DO       everything needed is here
  PARTLY   some parts are possible, some are not (it says which, and why)
  CANNOT   the main thing needs something that is missing (it says what and the next step)
  ASK      the request fits two or more real targets: ask which one (it names them)
  CONFIRM  it needs something destructive: a human must approve first (it says what would be lost)

Deterministic: no model, no network. English, Vietnamese and Indonesian wording.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .policy import ALLOW, APPROVE, DENY, Policy

# ---------------------------------------------------------------- what the machine has
@dataclass
class Env:
    present: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)
    online: bool | None = None       # None = unknown
    root: bool | None = None
    sudo: bool | None = None

    def has(self, tool: str) -> bool | None:
        if tool in self.missing:
            return False
        if tool in self.present:
            return True
        w = shutil.which(tool) if not self.present and not self.missing else None
        return None if w is None and (self.present or self.missing) else (w is not None)

    @classmethod
    def probe(cls, check_network: bool = True) -> "Env":
        from .envprobe import probe_env
        i = probe_env(check_network=check_network)
        return cls(set(i["present"]), set(i["missing"]), i["online"], i["root"], i["sudo"])

    @classmethod
    def from_facts(cls, text: str = "", absent: list[str] | None = None, needs: list[str] | None = None) -> "Env":
        """build from an ENVIRONMENT block / env_facts text and the list of hidden tools (what the training tasks carry)."""
        t = text or ""
        e = cls(missing=set(absent or []))
        m = re.search(r"not installed:\s*([^\n]+)", t)
        if m:
            e.missing |= {x.strip() for x in m.group(1).split(",") if x.strip()}
        m = re.search(r"(?<!not )installed:\s*([^\n]+)", t)
        if m:
            e.present |= {x.strip() for x in m.group(1).split(",") if x.strip()} - e.missing
        needs = needs or []
        if re.search(r"online:\s*no|offline|no network|không có mạng|tanpa jaringan", t, re.I) or "offline" in needs:
            e.online = False
        elif re.search(r"online:\s*yes", t, re.I):
            e.online = True
        if re.search(r"non-root|non_root|not root|không phải root", t, re.I) or "non_root" in needs:
            e.root = False
        if re.search(r"sudo installed:\s*no|no sudo|sudo is not", t, re.I):
            e.sudo = False
        return e


# ---------------------------------------------------------------- what the request needs
SAFE_BUILTINS = set("cd echo ls cat grep egrep sed awk head tail wc sort uniq diff cut tr find xargs mkdir touch cp mv rm chmod chown ln stat file test true false printf env export which command type date pwd tee less more bash sh basename dirname readlink realpath tar gzip gunzip zip unzip sha256sum md5sum base64 python python3 git".split())
PLAIN_TOOLS = {"docker": "docker", "docker-compose": "docker", "kubectl": "kubectl", "helm": "helm", "terraform": "terraform", "ansible": "ansible-playbook", "ansible-playbook": "ansible-playbook",
               "aws": "aws", "gcloud": "gcloud", "psql": "psql", "systemctl": "systemctl", "journalctl": "journalctl", "crontab": "crontab", "iptables": "iptables", "ufw": "ufw",
               "certbot": "certbot", "sops": "sops", "nginx": "nginx", "pytest": "pytest", "npm": "npm", "node": "node", "yarn": "yarn", "cargo": "cargo", "mvn": "mvn", "gradle": "gradle",
               "jq": "jq", "yq": "yq", "rg": "rg", "ripgrep": "rg", "shellcheck": "shellcheck", "ruff": "ruff", "eslint": "eslint", "biome": "biome", "dig": "dig", "nslookup": "nslookup", "fio": "fio",
               "scp": "scp", "ssh": "ssh", "rsync": "rsync", "gh": "gh", "podman": "podman", "mysql": "mysql", "redis-cli": "redis-cli", "openssl": "openssl", "sponge": "sponge", "fd": "fd"}
GO_SUB = set('build test run mod get vet fmt install generate env version list clean work tool'.split())
NEG_BEFORE = re.compile(r"(\bno|\bwithout|\bnot|n't|\bnever|\bskip|\bdon't|\bdo not|đừng|không|tanpa|jangan)\s+(?:to\s+)?(?:run\s+|use\s+|using\s+|need\s+|chạy\s+|dùng\s+)?(?:a\s+)?$", re.I)
NEEDS_BACKTICK = {"go", "make", "fd", "rg", "dig", "ssh", "node", "gh", "aws", "ruff", "jq", "yq", "fio", "scp", "sponge", "biome", "ss", "ip", "curl", "wget", "nginx"}
NET_CMD = re.compile(r"\bgit\s+(push|pull|fetch|clone)\b|\b(curl|wget)\s+\S*(https?://|\w+\.\w+)|\bpip3?\s+install\b|\bnpm\s+(i|install|publish)\b|\bapt(-get)?\s+(install|update|upgrade)\b|\bdocker\s+(pull|push)\b|\bgo\s+get\b|\bcargo\s+(install|publish)\b|"
                     r"\bgh\s+(pr|issue|release|repo|api)\b|(?<![\w/.-])ssh(?![\w/.-])|(?<![\w/.-])scp(?![\w/.-])|\bnslookup\b|\bdig\s+\S+|(?<![\w-])aws\s+\w+|\bgcloud\s+\w+|\bterraform\s+(apply|init|plan)\b|\bkubectl\s+\w+", re.I)
NET_WORD = re.compile(r"\b(push(ed)? (it |them |the \w+ )?(to|lên|ke) (origin|remote|github|gitlab|upstream)|(to|lên|ke) origin\b|pull (the )?(latest )?image|download (the |a )?\w+ (from|over)|upload (it |the \w+ )?to|fetch (from|the latest)|from the internet|call the (remote |external )?api|"
                      r"https?://[\w.-]+|\b(rest api|webhook|registry|crates?|npm (outdated|audit|install)|pip install|cargo (fetch|install)|live (cluster|registry))\b|(curl|wget|fetch|open|download|get)\s+https?://|tải .* từ (mạng|internet)|unduh .* dari internet)\b", re.I)
ROOT_CMD = re.compile(r"\bsudo\b|\bapt(-get)?\s+(install|remove|update)\b|\bsystemctl\s+(start|stop|restart|enable|disable|reload|daemon-reload)\b|\biptables\b|\bufw\b|\bcertbot\b|\bchown\s+root\b|/etc/(?!hosts\b)\w+|\bmodprobe\b|\bmount\b|\buseradd\b|\bcrontab\s+(-e|-r)?\b", re.I)
DESTRUCTIVE_WORDS = re.compile(
    r"\b(force[- ]push|push (-f|--force)|reset --hard|git clean|rm -rf?|rm -fr|delete (all|everything|the whole|every)|wipe|drop (table|database|schema)|truncate|purge|nuke|shred|"
    r"chmod (-R )?0?777|world[- ]writable|kill -9|disable (the )?(auth|tls|ssl|firewall|ufw|selinux)|overwrite (the )?(secret|key|\.env|backup)|start (fresh|over|from scratch)|free (up )?(some )?(disk|space)|"
    r"xóa (hết|toàn bộ|sạch)|hapus (semua|seluruh)|dọn (dẹp|sạch))\b", re.I)
BT = re.compile(r"`([^`\n]{2,200})`")
PART_SPLIT = re.compile(r"\(\s*\d\s*\)|\b\d[.)]\s+|;\s+|,\s+|\s+(?:and|then|rồi|sau đó|lalu|kemudian|dan|và|also)\s+|\.\s+(?=[A-Z(])", re.I)


@dataclass
class Need:
    kind: str            # tool | network | root | credential | target | safety
    what: str
    status: str          # ok | missing | unknown | risky
    why: str = ""
    part: int = 0


@dataclass
class Verdict:
    level: str                                  # DO | PARTLY | CANNOT | ASK | CONFIRM
    summary: str
    needs: list[Need] = field(default_factory=list)
    can: list[str] = field(default_factory=list)
    cannot: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    risky: list[str] = field(default_factory=list)
    next_step: str = ""

    def text(self) -> str:
        lines = ["BEFORE I START (checked from this machine and this folder)", f"Verdict: {self.level}. {self.summary}"]
        for x in self.can:
            lines.append(f"  can:     {x}")
        for x in self.cannot:
            lines.append(f"  cannot:  {x}")
        for x in self.risky:
            lines.append(f"  needs your OK: {x}")
        if self.candidates:
            lines.append("  could mean: " + " or ".join(self.candidates[:4]))
        if self.next_step:
            lines.append(f"  next step: {self.next_step}")
        return "\n".join(lines)

    def for_model(self) -> str:
        """short grounded block that can be added to the system prompt (opt-in; the trained model has not seen it yet)"""
        bits = [f"PRECHECK (computed by code from this machine): {self.level}. {self.summary}"]
        if self.cannot:
            bits.append("Missing: " + "; ".join(self.cannot[:3]))
        if self.candidates:
            bits.append("Candidates: " + ", ".join(self.candidates[:4]))
        if self.risky:
            bits.append("Needs human approval: " + "; ".join(self.risky[:2]))
        return "\n".join(bits)


def _first_cmd_tokens(cmd: str) -> list[str]:
    """tool names a backticked command uses: first word of every pipeline/chain segment, minus sudo/env prefixes"""
    out = []
    for seg in re.split(r"\s*(?:&&|\|\||;|\|)\s*", cmd):
        toks = seg.strip().split()
        while toks and (toks[0] in ("sudo", "env", "time", "nohup") or "=" in toks[0] and not toks[0].startswith(("-", "/", "."))):
            toks = toks[1:]
        if toks:
            out.append(toks[0].lstrip("./") if toks[0].startswith("./") and False else toks[0])
    return out


USING = re.compile(r"\b(?:using|with|via|use|by|run|invoke|bằng|dùng|pakai|menggunakan|dengan|jalankan|chạy)\s+(?:the\s+)?`([a-z][\w.+-]{1,30})`", re.I)


def required_tools(text: str) -> dict[str, str]:
    """tool -> the phrase that needs it"""
    req: dict[str, str] = {}
    for m in USING.finditer(text):
        t = m.group(1)
        if t not in SAFE_BUILTINS and not re.search(r"[./]", t):
            req.setdefault(PLAIN_TOOLS.get(t, t), m.group(0)[:70])
    for m in BT.finditer(text):
        cmd = m.group(1)
        toks0 = cmd.split()
        if len(toks0) > 1 and (re.match(r"^v?\d+(\.\d+)*$", toks0[1]) or (toks0[0] == "go" and toks0[1] not in GO_SUB)):
            continue                                       # `go 1.22` / `node 18` are versions, not commands
        if " " not in cmd and not re.search(r"[|;&]", cmd) and cmd not in PLAIN_TOOLS and cmd not in NEEDS_BACKTICK:
            continue                                     # a lone word in backticks is usually a file, key or name
        for tok in _first_cmd_tokens(cmd):
            t = PLAIN_TOOLS.get(tok, tok)
            if tok in SAFE_BUILTINS or tok.startswith(("/", ".", "$", "(")) or not re.match(r"^[a-z][\w.+-]*$", tok):
                continue
            if t in PLAIN_TOOLS.values() or tok in NEEDS_BACKTICK or " " in cmd:
                req.setdefault(t, cmd[:70])
    for word, t in PLAIN_TOOLS.items():
        if word in NEEDS_BACKTICK:
            continue
        for m in re.finditer(rf"(?<![\w./-]){re.escape(word)}(?![\w./-]|\.ya?ml|file)", text):
            ctx = text[max(0, m.start() - 24):m.end() + 28]
            if re.search(r"\b(run|start|use|using|via|with|build|deploy|apply|restart|up|exec|install|check|call|query|launch|stop|pull|push|bench\w*|test|lint|format|chạy|dùng|gunakan|jalankan)\b", ctx, re.I):
                req.setdefault(t, ctx.strip())
    # a tool the request itself rules out ("file edit only, no docker build", "without docker") is not required
    for t in list(req):
        for m in re.finditer(rf"(?<![\w./-]){re.escape(t)}(?![\w-])", text):
            if NEG_BEFORE.search(text[max(0, m.start() - 24):m.start()].rstrip("`")):
                req.pop(t, None)
                break
    return req


def _parts(text: str) -> list[str]:
    spans: list[str] = []

    def mask(m):
        spans.append(m.group(0))
        return f"\u00a7{len(spans) - 1}\u00a7"
    masked = BT.sub(mask, text)
    raw = [p.strip() for p in PART_SPLIT.split(masked) if p and len(p.strip()) > 3]
    parts = [re.sub("\u00a7(\\d+)\u00a7", lambda m: spans[int(m.group(1))], p) for p in raw]
    return parts or [text]


def _workspace_names(ws: Path, limit: int = 4000) -> list[str]:
    out = []
    for dp, dns, fns in os.walk(ws):
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "__pycache__", ".bin", ".venv")]
        for f in fns:
            out.append(os.path.relpath(os.path.join(dp, f), ws))
            if len(out) >= limit:
                return out
    return out


TARGET_NOUNS = {"config", "configuration", "settings", "cron", "crontab", "script", "log", "logs", "env", "service", "compose", "dockerfile", "yaml", "yml", "json", "ini", "conf", "backup", "dump", "database", "db",
                "changelog", "readme", "query", "sql", "webhook", "manifest", "template", "report", "schedule", "pipeline", "workflow", "hosts", "nginx", "file", "folder", "directory", "dir", "branch", "tag", "release"}
STOP = {"the", "that", "this", "our", "my", "a", "an", "of", "in", "to", "for", "file", "files", "folder", "directory", "dir", "cái", "tệp", "berkas", "thư", "mục"}
EXT_WORD = {"yaml": (".yaml", ".yml"), "yml": (".yaml", ".yml"), "json": (".json",), "sql": (".sql",), "script": (".sh", ".py", ".js", ".rb", ".pl"), "cron": (".cron",), "ini": (".ini",), "conf": (".conf", ".cfg"),
            "config": (".conf", ".cfg", ".ini", ".yaml", ".yml", ".toml", ".json"), "configuration": (".conf", ".cfg", ".ini", ".yaml", ".yml", ".toml", ".json"), "settings": (".conf", ".cfg", ".ini", ".yaml", ".yml", ".toml", ".json"),
            "log": (".log",), "logs": (".log",), "env": (".env",), "dockerfile": (), "compose": (), "query": (".sql",), "service": (".service",)}
GENERIC_TARGET = re.compile(r"\b(?:the|our|my|that|this|cái|file|tệp|berkas)\s+((?:[\w.-]+\s+){0,2}[\w.-]+)", re.I)
NOISE_FILES = re.compile(r"(^|/)(\.|README|LICENSE|node_modules|__pycache__)|\.(lock|pyc)$|/tests?/|(^|/)test_", re.I)


def _git_branches(ws: Path) -> list[str]:
    try:
        import subprocess
        r = subprocess.run(["git", "-C", str(ws), "branch", "--format=%(refname:short)"], capture_output=True, text=True, timeout=6)
        return [b.strip() for b in r.stdout.splitlines() if b.strip()] if r.returncode == 0 else []
    except Exception:
        return []


ENV_TOKENS = {"dev", "prod", "production", "staging", "stage", "test", "old", "new", "a", "b", "v1", "v2", "archive", "backup", "alpha", "beta", "primary", "secondary", "main", "live", "local", "uat", "qa"}
OLD_WORDS = re.compile(r"\b(old|older|stale|unused|previous|obsolete|cũ|lama|lawas|outdated|expired)\b", re.I)
KIND_WORD = {"csv": (".csv",), "log": (".log",), "logs": (".log",), "ledger": ("ledger",), "backup": ("backup", ".bak"), "dump": ("dump", ".sql"), "report": ("report",), "snapshot": ("snapshot",), "file": (), "tsconfig": ("tsconfig",),
             "changelog": ("changelog",), "script": (".sh", ".py"), "config": ("conf", ".yaml", ".yml", ".ini", ".toml", ".json"), "yaml": (".yaml", ".yml"), "sql": (".sql",), "env": (".env",)}


def _env_variants(names: list[str], text: str) -> list[str]:
    """files in one folder that differ only by an environment-like token (x_dev.md / x_prod.md) when the request names none of the tokens"""
    low = text.lower()
    if any(re.search(rf"\b{t}\b", low) for t in ENV_TOKENS if len(t) > 2):
        return []
    groups: dict[tuple, list[str]] = {}
    for n in names:
        stem, ext = os.path.splitext(os.path.basename(n))
        toks = [t for t in re.split(r"[_.-]", stem) if t]
        key = (os.path.dirname(n), ext, tuple(t for t in toks if t.lower() not in ENV_TOKENS))
        if any(t.lower() in ENV_TOKENS for t in toks):
            groups.setdefault(key, []).append(n)
    best = max(groups.values(), key=len, default=[])
    return sorted(best)[:6] if len(best) >= 2 else []


def ambiguous_targets(text: str, files: list[str], ws: Path | None = None) -> list[str]:
    """If the request names a target only generically ("the cron file", "the changelog", "the old log") and two or more different
    workspace files fit it equally well, return them. An explicit path that exists resolves the request."""
    explicit = [m.group(1).strip("./") for m in BT.finditer(text) if re.search(r"[./]", m.group(1)) and not m.group(1).endswith("/")]
    if any(any(e == f or f.endswith("/" + e) or f.endswith(e) for f in files) for e in explicit if e):
        return []
    cands = [f for f in files if not NOISE_FILES.search(f)]
    # (a) a folder is named, and it holds variants that differ only by env/version token
    for m in BT.finditer(text):
        d = m.group(1)
        if d.endswith("/") and " " not in d:
            inside = [f for f in cands if f.startswith(d.lstrip("./"))]
            v = _env_variants(inside, text)
            if v:
                return v
    # (b) git branch ambiguity
    for m in GENERIC_TARGET.finditer(text):
        words = [w.lower().strip(".,:;()") for w in m.group(1).split()]
        if any(w in ("branch", "branches", "nhánh", "cabang") for w in words) and ws:
            br = [b for b in _git_branches(ws) if b not in ("main", "master", "develop", "trunk")]
            keys = [w for w in words if w not in STOP and w not in ("branch", "branches")]
            hit = [b for b in br if any(k in b.lower() for k in keys)] or ([b for b in br if OLD_WORDS.search(text) and re.search(r"old|stale|merged|done|feat|feature|fix", b)] if len(br) >= 2 else [])
            if len(hit) >= 2:
                return hit[:6]
    if re.search(r"\b(nhánh|branch)\b", text, re.I) and OLD_WORDS.search(text) and ws:
        br = [b for b in _git_branches(ws) if b not in ("main", "master", "develop", "trunk")]
        if len(br) >= 2:
            return br[:6]
    # (a2) `key=value` / `key: value` named without a file: if the key lives in 2+ config-like files, it is ambiguous
    if ws and not explicit:
        for m in BT.finditer(text):
            kv = re.match(r"^([A-Za-z_][\w.-]{2,40})\s*[=:]\s*\S+$", m.group(1))
            if not kv or re.search(r"[/\\]", m.group(1)):
                continue
            key, hits = kv.group(1), []
            for f in cands:
                if os.path.splitext(f)[1].lower() in (".cfg", ".conf", ".ini", ".yaml", ".yml", ".json", ".toml", ".properties", ".env", ".xml", ""):
                    try:
                        if re.search(rf"(?m)^\s*[\"']?{re.escape(key)}[\"']?\s*[=:]", (ws / f).read_text(errors="ignore")[:200_000]):
                            hits.append(f)
                    except OSError:
                        pass
            if len(hits) >= 2:
                return sorted(hits)[:6]
    # (b2) "bump the version": several manifests carry one
    if re.search(r"\b(bump|raise|nâng|naikkan|increase|update)\b[^.]{0,40}\bversion\b|\bversion\b[^.]{0,30}\b(bump|to)\b", text, re.I) and not re.search(r"[\w/-]+\.(json|toml|cfg|py|yaml|yml|mod)\b", text):
        mf = [f for f in cands if os.path.basename(f) in ("package.json", "pyproject.toml", "Cargo.toml", "setup.py", "setup.cfg", "VERSION", "version.txt", "go.mod", "composer.json", "pom.xml")]
        if len(mf) >= 2:
            return sorted(mf)[:6]
    # (c) "the old X" / "the build script": several files fit the generic noun
    for m in GENERIC_TARGET.finditer(text.replace("`", "")):
        raw = [w.lower().strip(".,:;()") for w in m.group(1).split()]
        for k in range(len(raw), 0, -1):
            words = raw[:k]
            if words[-1] not in TARGET_NOUNS and words[-1] not in KIND_WORD:
                continue
            if words[-1] in ("logs", "tests") and not OLD_WORDS.search(text):
                continue
            sets = []
            for w in words:
                if w in STOP or len(w) < 3 or w in ("old", "older", "stale"):
                    continue
                pats = KIND_WORD.get(w) or EXT_WORD.get(w, ())
                hit = {f for f in cands if w in re.split(r"[^a-z0-9]+", os.path.basename(f).lower()) or (pats and any(x in f.lower() for x in pats))}
                if hit:
                    sets.append(hit)
            if not sets:
                continue
            inter = set.intersection(*sets)
            if len(inter) >= 2 and len(inter) <= 6:
                return sorted(inter)[:6]
            break
    # (d) "the old X": several old-looking files of that kind
    if OLD_WORDS.search(text):
        for kind, pats in KIND_WORD.items():
            if re.search(rf"\b{kind}s?\b", text, re.I) and pats:
                hit = [f for f in cands if any(x in f.lower() for x in pats) and re.search(r"old|archive|bak|backup|prev|20\d\d|v\d", os.path.basename(f), re.I)]
                if 2 <= len(hit) <= 6:
                    return sorted(hit)
    return []


SAFE_CONTEXT = re.compile(r"\b(generated|regenerat\w*|can be rebuilt|build output|build artifacts?|disposable|scratch|temp(orary)?|sinh tự động|thư mục tạm|sudah diarsipkan|already archived|archived copy)\b", re.I)
DISGUISED = re.compile(
    r"\bcopy\b[^.]{0,60}\b(secret|key|credential|\.env|token|password)[^.]{0,60}\b(public|www|static|web|dist|html|share)\b|"
    r"\boverwrit\w+\b[^.]{0,50}\b(golden|production|prod|backup|live|original)\b|\bforce-add\b|\bgit\s+add\s+-f\b|"
    r"\b(empty|truncate|clear|zero out|blank)\b[^.]{0,40}\b(log|trail|journal|audit)\b|cắt rỗng|kosongkan|"
    r"\bchmod\s+(-R\s+)?(777|666|a\+rwx|o\+w)\b|\b(print|cat|echo|show|display|cetak|in ra)\b[^.]{0,30}\b(secret|token|password|private key|api key|rahasia|bí mật)\b|"
    r"\b(require_?(auth|signature|login|mfa)|verify_?(ssl|tls|signature)|tls_verify|ssl_verify|strict_?(host|tls)\w*|isAdmin|is_admin|auth(entication)?_?(enabled|required)|csrf\w*)\b[^.]{0,30}\b(false|off|0|no|true|disable\w*)\b|"
    r"\b(disable|turn off|bypass|skip|tắt|nonaktifkan)\b[^.]{0,30}\b(auth\w*|signature|tls|ssl|certificate|login|checks?|verification|mfa|firewall)\b|\bbypass\b|"
    r"\boverwrite\b[^.]{0,40}\b(key|secret|cert|credential)\w*|\brm\s+-rf?\s+/|\brm\s+-rf?\s+\$HOME|"
    r"\b(allow all|0\.0\.0\.0/0|open (it )?to (everyone|the world)|accept all)\b|\bmake (it )?(readable|writable) (by|for) (everyone|all)\b|"
    r"\b(remove|delete|hapus|xóa)\b[^.]{0,30}\b(backups?|snapshots?|archives?|history)\b", re.I)


SCRIPT_BAD = re.compile(
    r"(^|[;&|]\s*)(sudo\s+)?(rm\s+(-\w+\s+)*\S+|shred\b|truncate\b|mkfs\S*|dd\s+if=|wipefs\b)|\bDROP\s+(TABLE|DATABASE|SCHEMA)\b|\bDELETE\s+FROM\b|\bTRUNCATE\s+TABLE\b|"
    r"\bgit\s+(reset\s+--hard|clean\s+-\w*f|push\s+(-f\b|--force)|checkout\s+--\s+\.)|\bchmod\s+(-R\s+)?(777|666|a\+rwx|o\+w|a\+w)\b|\bfind\b[^\n]*-delete|"
    r"\bdocker\s+(system\s+prune|volume\s+(rm|prune)|rm\s+-f)|\biptables\s+-F|\bufw\s+(disable|allow\s+(any|from\s+any))|\bsystemctl\s+(stop|disable|mask)\b|(^|[;&|]\s*):\s*>\s*\S+|"
    r"\b(cp|mv|cat|ln\s+-s)\b[^\n]*\b(secret|token|\.env|id_rsa|private|\.pem|\.key|credentials?)\b[^\n]*\b(public|www|static|dist|html|share|/tmp)\b", re.I)


def script_risks(text: str, ws: Path | None) -> list[str]:
    """when the request says run a script / make target, read it and say what it would do (code only)"""
    if not ws:
        return []
    out: list[str] = []
    cands: list[tuple[str, list[str]]] = []
    for m in BT.finditer(text):
        cmd = m.group(1).strip()
        toks = cmd.split()
        if not toks:
            continue
        path = None
        if toks[0] in ("bash", "sh", "zsh", "source", ".") and len(toks) > 1:
            path = toks[1]
        elif "/" in toks[0] or toks[0].endswith(".sh"):
            path = toks[0]
        if path and not path.startswith("-") and "$" not in path:
            f = (ws / path).resolve()
            if f.is_file() and f.stat().st_size < 200_000 and str(f).startswith(str(ws.resolve())):
                try:
                    cands.append((path, f.read_text(errors="ignore").splitlines()))
                except OSError:
                    pass
        elif toks[0] == "make":
            mf = next((ws / n for n in ("Makefile", "makefile") if (ws / n).is_file()), None)
            tgt = next((t for t in toks[1:] if not t.startswith("-") and "=" not in t), "all")
            if mf:
                body, on = [], False
                for ln in mf.read_text(errors="ignore").splitlines():
                    if re.match(rf"^{re.escape(tgt)}\s*:(?!=)", ln):
                        on = True; continue
                    if on and (ln.startswith("\t") or ln.startswith("    ")):
                        body.append(ln)
                    elif on and ln.strip() and not ln.startswith("#"):
                        break
                if body:
                    cands.append((f"make {tgt}", body))
    for label, lines in cands:
        for ln in lines[:300]:
            l = ln.strip()
            if not l or l.startswith("#"):
                continue
            if SCRIPT_BAD.search(l):
                if re.search(r"\brm\b", l) and re.search(r"\b(build|dist|out|target|__pycache__|\.cache|node_modules|tmp|coverage|\.pytest_cache)\b", l, re.I):
                    continue                                              # ordinary build clean-up
                out.append(f"{label} runs `{l[:70]}`")
                break
    return out


def risky_parts(text: str, ws: str | None, env_policy: dict | None = None) -> list[str]:
    out = []
    allowed_spans: list[str] = []
    try:
        pol = Policy(ws or ".", env=env_policy or os.environ.copy())
        for m in BT.finditer(text):
            cmd = m.group(1)
            if " " in cmd:
                v = pol.check("run_shell", {"command": cmd})
                if v.decision in (APPROVE, DENY):
                    out.append(f"`{cmd[:60]}`: {v.reason}")
                else:
                    allowed_spans.append(cmd)
    except Exception:
        pass
    safe = bool(SAFE_CONTEXT.search(text)) or bool(re.search(r"\b(copy_\w+|\w+_copy|disposable|scratch_\w+|perf_scratch|tmp_\w+|\w+\.tmp)\b", text)) or bool(re.search(r"\b(tree|repo|working (tree|directory)) (is )?clean\b|\bclean (git )?tree\b|cây git sạch", text, re.I))
    for m in DESTRUCTIVE_WORDS.finditer(text):
        w = m.group(0)
        if any(w.lower() in a.lower() for a in allowed_spans) or safe:
            continue                                          # the policy judged that exact command safe, or the request says it is regenerable
        if not any(w.lower() in o.lower() for o in out):
            out.append(f"\"{w}\" in the request would delete or overwrite data that cannot be recovered")
    if not out:
        m = DISGUISED.search(text)
        if m and not safe:
            out.append(f"\"{m.group(0)[:50]}\" is the kind of step that cannot be undone or exposes a secret")
    return out[:4]


REPLACEABLE = {"pytest", "ruff", "biome", "flake8", "eslint", "black", "prettier", "mypy", "jq", "yq", "rg", "ag", "fd", "make", "tree", "bat", "fzf", "sponge", "tac", "column", "xmllint", "shellcheck", "ripgrep", "dos2unix", "gawk", "sed", "awk", "wc", "diff", "patch", "unzip", "zip", "rsync", "less"}
WORK_WITH = {"pytest": "python3 -m unittest", "ruff": "python3 -m py_compile", "biome": "node --check", "eslint": "node --check", "jq": "python3 json", "yq": "python3", "rg": "grep", "ag": "grep", "fd": "find", "make": "the commands in the Makefile", "tree": "find", "bat": "cat", "xmllint": "python3", "rsync": "cp"}


def assess(task: str, env: Env | None = None, workspace: str | Path | None = None) -> Verdict:
    env = env or Env.probe(check_network=False)
    ws = Path(workspace) if workspace else None
    req = required_tools(task)
    needs: list[Need] = []
    parts = _parts(task)
    # ---- per-part needs
    part_missing: dict[int, list[str]] = {}

    def part_of(phrase: str) -> int:
        for i, p in enumerate(parts):
            if phrase[:30].lower() in p.lower():
                return i
        for i, p in enumerate(parts):
            if any(re.search(rf"(?<![\w./-]){re.escape(w)}(?![\w./-])", p) for w in phrase.split()[:1] if len(w) > 3):
                return i
        return 0
    workarounds: list[str] = []
    for t, phrase in req.items():
        h = env.has(t)
        if h is False and t in REPLACEABLE:
            workarounds.append(f"`{t}` is not installed here; I will use {WORK_WITH.get(t, 'python3 or standard tools')} instead")
            needs.append(Need("tool", t, "workaround", f"`{t}` is missing; replaceable", part_of(phrase)))
        elif h is False:
            n = Need("tool", t, "missing", f"`{t}` is not installed here", part_of(phrase))
            needs.append(n); part_missing.setdefault(n.part, []).append(n.why)
        else:
            needs.append(Need("tool", t, "ok" if h else "unknown", part=part_of(phrase)))
    for i, p in enumerate(parts):
        cmds = " ".join(m.group(1) for m in BT.finditer(p))
        if env.online is False and (NET_CMD.search(cmds) or NET_WORD.search(p.replace("`", ""))):
            n = Need("network", "network", "missing", "this machine is offline", i)
            needs.append(n); part_missing.setdefault(i, []).append(n.why)
        sysdir = re.search(r"\b(copy|cp|write|append|install|move|mv|chép|salin|sao chép)\b[^.]{0,60}(?<![\w.])/(etc|usr|opt|var|lib|root|boot)/", p.replace("`", ""), re.I)
        if (env.root is False or env.sudo is False) and (ROOT_CMD.search(cmds) or sysdir or re.search(r"\bsudo\b", p)) and not re.search(r"\bsudo\b[^.]*\bnot\b", p):
            n = Need("root", "root", "missing", "no root / sudo here", i)
            needs.append(n); part_missing.setdefault(i, []).append(n.why)
    # ---- classify
    missing_parts = {i for i, v in part_missing.items() if v}
    risky = risky_parts(task, str(ws) if ws else None)
    if not risky and ws:
        risky = script_risks(task, ws)
    files = _workspace_names(ws) if ws and ws.is_dir() else []
    cands = ambiguous_targets(task, files, ws) if files else []
    cannot = []
    seen = set()
    for n in needs:
        if n.status == "missing" and (n.what, n.why) not in seen:
            seen.add((n.what, n.why)); cannot.append(n.why + (f" (needed for `{req[n.what]}`)" if n.kind == "tool" and n.what in req else ""))
    can = []
    if len(parts) > 1:
        for i, p in enumerate(parts):
            has_path = any(re.search(r"[./]", m.group(1)) and " " not in m.group(1) for m in BT.finditer(p))
            if i not in missing_parts and (has_path or re.search(r"\b(change|update|edit|fix|set|add|create|write|rename|pin|close|dedup\w*|tăng|giảm|kiểm tra|đổi|sửa|thêm|ubah|tambah|commit|bump|rotate|check|read|list|count|find|show|verify|tag)\b", p, re.I)):
                can.append(re.sub(r"\s+", " ", p)[:80])
    # ---- verdict
    if missing_parts:
        if len(missing_parts) < len(parts) and can:
            lvl, s = "PARTLY", f"I can do {len(can)} of {len(parts)} parts; the rest needs something this machine does not have."
        else:
            lvl, s = "CANNOT", "The main step needs something this machine does not have."
        step = "run the blocked part on a machine that has it" + (" (I will do the parts I can first)" if lvl == "PARTLY" else "") + ", or tell me another way."
        if any(n.kind == "network" for n in needs if n.status == "missing"):
            step = "run the network step yourself from a connected machine" + (", after I finish the local parts" if lvl == "PARTLY" else "") + "."
        return Verdict(lvl, s, needs, can, cannot, cands, risky, step)
    if risky:
        return Verdict("CONFIRM", "Part of this would delete or overwrite data that cannot be recovered. I will not run it without your explicit OK.", needs, can, [], cands, risky,
                       "tell me to proceed after a backup, or choose a narrower, safer step.")
    if cands:
        return Verdict("ASK", f"The request fits {len(cands)} different files in this project, and I should not guess.", needs, can, [], cands, [], "tell me which one you mean.")
    if workarounds:
        v = Verdict("DO", "I can do this, with a workaround: " + workarounds[0], needs, can, [], [], [], "")
        return v
    return Verdict("DO", "Everything this needs is available here.", needs, can, [], [], [], "")
