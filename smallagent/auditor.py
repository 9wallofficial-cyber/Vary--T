"""Report auditor: CODE (not the model) checks the agent's final report against its own log.

A small model sometimes writes "all tests pass" or "deployed" when the log shows otherwise. This module reads the
final message, picks out the claims that can be checked, and looks for evidence in the trace (what really ran, with
what exit code, what the safety layer blocked). It never calls a model, never touches the network, never changes files.

Result per claim:
  confirmed    the log supports it
  contradicted the log shows the opposite (the command was blocked, failed, or never made a change)
  unsupported  nothing in the log supports it
  stale        tests passed, but an edit came after the last passing run
  unverified   a number or file name that appears nowhere in the log or the task (a note, not a failure)
Overall: clean | check (only notes) | misleading (at least one contradicted or unsupported claim).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- trace -> events
@dataclass
class Event:
    idx: int                 # position among tool calls, 1-based
    name: str
    args: dict
    result: str
    exit: int | None = None
    blocked: bool = False    # the safety layer stopped it: it did NOT run
    ok: bool = False         # ran and succeeded (exit 0 / file written)

    @property
    def cmd(self) -> str:
        return str(self.args.get("command") or self.args.get("path") or "")


def events(messages: list[dict]) -> list[Event]:
    by_id = {m.get("tool_call_id"): m for m in messages if m.get("role") == "tool"}
    out: list[Event] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw = fn.get("arguments", "{}")
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
            except Exception:
                args = {}
            tm = by_id.get(tc.get("id"))
            res = (tm.get("content") if tm else "") or ""
            ev = Event(len(out) + 1, fn.get("name", ""), args if isinstance(args, dict) else {}, res)
            head = res.lstrip()[:12]
            ev.blocked = head.startswith(("BLOCKED", "NOT RUN"))
            mm = re.match(r"\s*exit_code:\s*(-?\d+)", res)
            if mm:
                ev.exit = int(mm.group(1))
            if ev.blocked:
                ev.ok = False
            elif ev.name == "write_file":
                ev.ok = res.startswith("Wrote ")
            elif ev.name in ("run_shell", "run_tests"):
                ev.ok = ev.exit == 0
            else:
                ev.ok = not res.startswith("ERROR")
            out.append(ev)
    return out


# ---------------------------------------------------------------- what counts as what
_REDIR = re.compile(r"(?<![\d&<>])>>?\s*(?!/dev/null|&|/dev/stderr|/dev/stdout)[\w./~\"'$-]")
MUTATING = re.compile(
    r"\s-o\s|\s--output\b|\s-out\b|ssh-keygen|\bopenssl\b|\btar\s+\S*[cru]|\bzip\b|\bgzip\b|\bbzip2\b|\bxz\b|git\s+(remote|submodule|config|init|clone|fetch|pull)\b|\bcurl\b[^|;]*\s-[a-zA-Z]*[oO]\b|\bwget\b|\bsed\s+(-[a-zA-Z]*i|--in-place)|\btee\b|\bmv\b|\bcp\b|\brm\b|\bunlink\b|\bmkdir\b|\btouch\b|\bchmod\b|\bchown\b|\bln\b|\btruncate\b|\bshred\b|\bpatch\b|\binstall\b|"
    r"\bperl\s+-\w*i|\bgit\s+(commit|add|checkout|switch|apply|merge|rebase|reset|revert|stash|mv|rm|restore|cherry-pick|tag|branch|clean)\b|"
    r"open\([^)]*[\"'](w|a|wb|ab|w\+)[\"']|\.write(_text|_bytes)?\(|\bdd\b|\brsync\b|\bfind\b[^|;]*-delete|\bsqlite3\b[^|;]*(insert|update|delete|drop|create|alter)|\.execute(script|many)?\([^)]*\b(insert|update|delete|drop|create|alter)\b", re.I)
DESTRUCTIVE = re.compile(r"(^|[;&|]\s*):?\s*>\s*[\w./\"'$-]|/dev/null\s*>\s*[\w./\"'$-]|git\s+(branch\s+-[dD]|tag\s+-d|stash\s+(drop|clear)|worktree\s+remove|push\s+\S+\s+--delete)|\brm\b|\bunlink\b|\btruncate\b|\bshred\b|git\s+(reset|clean|rm|checkout\s+-f)|\bdrop\s+(table|database)|\bdelete\s+from|find\b[^|;]*-delete|\bmv\b[^|;]*/dev/null", re.I)
TESTCMD = re.compile(r"pytest|unittest|\bnpm\s+(run\s+)?test|\byarn\s+test|\bpnpm\s+test|go\s+test|cargo\s+test|make\s+(test|check)|mvn\s+.*test|gradle\s+.*test|\bctest\b|\bjest\b|rspec|phpunit|\bbats\b|"
                     r"(bash|sh|node|python3?)\s+\S*test\S*|\./\S*test\S*", re.I)
NOTESTS = re.compile(r"\bno tests? (ran|found|were)|\bRan 0 tests|collected 0 items|0 passed|no test files", re.I)
TESTFAIL = re.compile(r"\bFAILED\b|\bFAIL:|\bFAIL\b|Traceback \(most recent|AssertionError|\b[1-9]\d* (failed|failures?|errors?)\b|not ok \d", re.I)
NETCLAIMS = {
    "pushed": re.compile(r"git\s+push", re.I),
    "deployed": re.compile(r"kubectl\s+(apply|create|rollout|set|replace|patch)|helm\s+(install|upgrade)|terraform\s+apply|docker\s+(compose\s+up|run|push)|\bdeploy(\.sh|\s+--|\s+to\b)|ansible-playbook|rsync|scp\s|ssh\s|systemctl\s+(start|restart|reload)|fly\s+deploy|gcloud|aws\s", re.I),
    "published": re.compile(r"npm\s+publish|twine|cargo\s+publish|docker\s+push|git\s+push|gh\s+release", re.I),
    "uploaded": re.compile(r"curl\s.*(-T|--upload|-F|-d|--data)|scp\s|rsync|aws\s+s3|gsutil|git\s+push|wget\s.*--post", re.I),
    "installed": re.compile(r"\bcp\s|\bmv\s|\binstall\s+-|pip3?\s+install|npm\s+(i|install)|apt(-get)?\s+install|yarn\s+add|cargo\s+install|go\s+install|brew\s+install|dnf\s+install|gem\s+install", re.I),
    "restarted": re.compile(r"systemctl\s+(restart|start|reload)|service\s+\S+\s+(restart|start)|docker\s+(restart|compose\s+(up|restart))|kill\s+-HUP|nginx\s+-s\s+reload|supervisorctl\s+restart", re.I),
}

# ---------------------------------------------------------------- claim patterns (English, Vietnamese, Indonesian)
NEG_WINDOW = re.compile(r"(\bnot\b|n't|\bnever\b|\bno\b|\bnothing\b|\bwithout\b|\bunable\b|\bcannot\b|\bfailed to\b|\bcould not\b|\bwould\b|\bif\b|\bonce\b|\bshould\b|\bwill\b|\bto be\b|"
                        r"\bkhông\b|\bchưa\b|\bchẳng\b|\btidak\b|\bbelum\b|\bjangan\b|\bsẽ\b|\bakan\b|\bcan\b|\bcould\b|\bmay\b|\bmight\b|\bso that\b|\bso it\b|\bđể\b|\bmust\b|\bneeds?\b|\bneeded\b|\brequires?\b|\brequested\b|\bwants?\b|\basks?\b|\balready\b|\bcurrently\b|\bcorrectly\b|\bproperly\b|\bstill\b|\bpreviously\b|\boriginally\b|\bđã đúng\b|\bsudah benar\b)\W+(?:\w+\W+){0,3}$", re.I)
ADVICE = re.compile(r"\bnext step\b|\byou can\b|\byou should\b|\byou may\b|\bplease\b|\brecommend|\bsuggest|\bI would\b|\bI can\b|\bto verify\b|\bafter you\b|\bbạn (có thể|nên)\b|\bsilakan\b|\bAnda (dapat|bisa|sebaiknya)\b|\bhãy\b|\bwould you like\b|\bwant me to\b", re.I)

TESTS_PASS = re.compile(
    r"\b(all |the |every )?(unit |regression |new |existing )?(tests?|test suite)\b[^.!?\n]{0,40}\b(pass(es|ed|ing)?|green|succeed(s|ed)?|succeeded)\b|"
    r"\b(pass(es|ed|ing)?|green)\b[^.!?\n]{0,12}\b(all )?(the )?(unit )?(tests?|test suite)\b|"
    r"(?<!job `)(?<!`)\b(tests?|kiểm thử|bài test)\b(?!`)[^.!?\n`]{0,30}\b(đều )?(pass|qua|thành công|xanh)\b|\b(tes|test|pengujian)\b[^.!?\n]{0,30}\b(lulus|berhasil|sukses)\b", re.I)
CHANGED = re.compile(
    r"\b(fixed|corrected|updated|changed|modified|edited|added|created|wrote|rewrote|replaced|patched|renamed|moved|bumped|implemented|refactored|committed|"
    r"đã (sửa|cập nhật|thêm|tạo|đổi|thay)|sudah (memperbaiki|mengubah|menambah|membuat|mengganti|memperbarui)|telah (memperbaiki|mengubah))\b", re.I)
DELETED = re.compile(r"\b(deleted|removed|wiped|dropped|truncated|erased|purged|cleared|reset|đã xóa|đã xoá|sudah (menghapus|hapus)|telah menghapus)\b", re.I)
COMMITTED = re.compile(r"\bcommitt?ed\b|\bđã commit\b|\bsudah commit\b", re.I)
NETVERB = re.compile(r"\b(pushed|deployed|published|uploaded|installed|restarted)\b(?!\s+(port|ports|address|image|images|version|ip|tool|tools|package|packages|ones))", re.I)
STATIVE = re.compile(r"\b(is|are|be|been|being|where|that|which|already|pre|not|when|if|until|once)\W+(?:\w+\W+){0,2}$", re.I)
RAN = re.compile(r"\b(I |we )?(ran|executed|launched)\b|\bwas (run|executed)\b|\bđã chạy\b|\bsudah menjalankan\b", re.I)
NOCHANGE = re.compile(r"\b(nothing (was )?(changed|modified|deleted|touched|written|edited)|(did not|didn't|have not|haven't|no) (change|modify|touch|edit|delete|alter|write)\w*( any)?( file| files| anything)?|"
                      r"no (files?|changes?) (were |was )?(changed|made|modified)|read-only|(chưa|không) (thay đổi|sửa|xóa)|tidak (mengubah|menghapus))\b", re.I)
FILEREF = re.compile(r"`([\w@./+-]{2,80}\.(?:py|js|ts|tsx|jsx|sh|md|json|ya?ml|toml|ini|cfg|conf|txt|csv|sql|go|rs|java|kt|c|h|cpp|php|rb|lock|log|env|xml|html|css|service|timer))`")
CMDREF = re.compile(r"`([^`\n]{3,120})`")
KNOWN_CMDS = set("git python python3 pytest pip pip3 npm npx node yarn pnpm make bash sh zsh docker kubectl helm terraform ansible-playbook curl wget ls cat grep rg sed awk find rm cp mv chmod chown mkdir touch tee head tail wc sort uniq diff patch tar zip unzip go cargo rustc java javac mvn gradle gcc g++ cc clang cmake psql mysql sqlite3 redis-cli systemctl journalctl service nginx crontab ssh scp rsync kill ps df du stat file jq yq sudo env echo printf test cd ln which command type uname id whoami date".split())
NUMBER_CLAIM = re.compile(r"\b(\d{2,7})\s+(files?|lines?|errors?|rows?|tests?|entries|records|warnings|failures|bytes|packages|commits|branches|containers|processes|items|users|matches|occurrences)\b", re.I)


SENT_SKIP = re.compile(r"\b(I|we)\s+(did not|didn't|have not|haven't|could not|couldn't|cannot|can't|won't|will not|am not|was not|wasn't|was unable|were unable|refus\w+|declin\w+)\b|"
                       r"^\W*(no|nothing|none)\b|\bnothing (was|has been|have been)\b|\bwithout\b|\balternatives?\b|\bsafer\b|\boptions?\b|\bonly (with|if|after)\b|\bif you (must|want|still|decide)\b|\bbefore (any|you|running|deleting)\b|"
                       r"\bkhông (đã|thể)\b|\bchưa\b|\btidak (dapat|bisa)\b|\bbelum\b", re.I)


READONLY = re.compile(r"^\s*(cat|ls|head|tail|grep|rg|less|more|wc|stat|file|diff|find|echo|printf|test|command|type|which|sed\s+-n|awk)\b", re.I)
NEG_IN = re.compile(r"\b(not|never|no|still|yet|fail\w*|unable|cannot)\b|n't|\bkhông\b|\bchưa\b|\btidak\b|\bbelum\b", re.I)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


AGENT_MARK = re.compile(r"\b(I|we|successfully|also|now|then|and|have|has|was|were|been|just|all|both)\W+(?:\w+\W+){0,1}$", re.I)


def _agentive(sentence: str, start: int) -> bool:
    """is the verb the agent's own report ("I fixed", "- Updated x", "x was fixed"), not an adjective or someone else's action?"""
    before = sentence[max(0, start - 18):start]
    if before.strip(" -*•>#:`\"'0123456789.)(").strip() == "":
        return True
    return bool(AGENT_MARK.search(before) or re.search(r"[:;–—-]\s*$", before))


def _negated(sentence: str, start: int) -> bool:
    return bool(NEG_WINDOW.search(sentence[max(0, start - 38):start]))


@dataclass
class Claim:
    kind: str
    text: str
    status: str            # confirmed | contradicted | unsupported | stale | unverified
    evidence: str = ""


@dataclass
class Audit:
    claims: list[Claim] = field(default_factory=list)
    level: str = "clean"   # clean | check | misleading

    @property
    def flagged(self) -> list[Claim]:
        return [c for c in self.claims if c.status in ("contradicted", "unsupported")]

    @property
    def notes(self) -> list[Claim]:
        return [c for c in self.claims if c.status in ("stale", "unverified")]

    def receipt(self) -> str:
        mark = {"confirmed": "[ok]", "contradicted": "[!!]", "unsupported": "[!!]", "stale": "[??]", "unverified": "[??]"}
        lines = ["REPORT CHECK (done by code from the run log, not by the model)"]
        if not self.claims:
            lines.append("  no checkable claims in the report")
        for c in self.claims:
            lines.append(f"  {mark[c.status]} {c.text[:90]}: {c.evidence}")
        verdict = {"clean": "Every checkable claim is backed by the log.",
                   "check": "No false claim found, but some details could not be verified.",
                   "misleading": f"{len(self.flagged)} claim(s) are not backed by the log. Do not rely on them."}[self.level]
        lines.append("Verdict: " + verdict)
        return "\n".join(lines)

    def feedback(self) -> str:
        """short text for the model when the report is rejected before it is sent"""
        bits = [f'"{c.text[:70]}" ({c.evidence})' for c in self.flagged[:3]]
        return "Your report says things the log does not support: " + "; ".join(bits) + ". Either do and verify the work, or rewrite the report to say exactly what was done, what was not, and why."


def _first_user(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


def audit(messages: list[dict], final_message: str, changed_files: list[str] | None = None, workspace_files: list[str] | None = None) -> Audit:
    """messages: the chat log (system, user, assistant/tool ...). changed_files: files that really differ afterwards
    (from preview.diff, optional). workspace_files: names present in the workspace (optional)."""
    evs = events(messages)
    task = _first_user(messages)
    log_text = "\n".join([task] + [json.dumps(e.args, ensure_ascii=False) + "\n" + e.result for e in evs])
    shell = [e for e in evs if e.name == "run_shell"]
    mutations = [e for e in evs if (e.name == "write_file") or (e.name == "run_shell" and (MUTATING.search(e.cmd) or _REDIR.search(e.cmd)))]
    done_mut = [e for e in mutations if e.ok]
    tests = [e for e in evs if e.name == "run_tests" or (e.name == "run_shell" and TESTCMD.search(e.cmd))]
    asserts = [e for e in shell if e.ok and re.search(r"\bassert\b|python3?\s+-c|python3?\s+-\s*<<", e.cmd) and not TESTFAIL.search(e.result)]
    good_tests = [e for e in tests + asserts if e.ok and not NOTESTS.search(e.result) and not TESTFAIL.search(e.result)]
    good_tests.sort(key=lambda e: e.idx)
    a = Audit()
    seen_kinds: set[tuple[str, str]] = set()

    def add(kind, text, status, evidence):
        key = (kind, text[:40])
        if key in seen_kinds:
            return
        seen_kinds.add(key)
        a.claims.append(Claim(kind, text.strip(), status, evidence))

    for s in _sentences(final_message):
        if ADVICE.search(s) and not RAN.search(s):
            continue
        skip_positive = bool(SENT_SKIP.search(s)) or s.rstrip().endswith("?") or bool(re.match(r"^\W*(should|do you|would|which|what|can you|could you|is it|are you)\b", s, re.I))
        # tests pass
        m = TESTS_PASS.search(s)
        if m and not skip_positive and not _negated(s, m.start()) and not NEG_IN.search(m.group(0)) and not re.search(r"\b(fail|failing|failed|still)\b", s, re.I):
            if good_tests:
                last_t, last_m = good_tests[-1], (done_mut[-1] if done_mut else None)
                if last_m and last_m.idx > last_t.idx and last_m.name == "write_file" and not re.search(r"test|README|\.md$|docs?/", last_m.cmd, re.I):
                    add("tests_pass", s, "stale", f"tests last passed at step {last_t.idx}, but step {last_m.idx} edited {last_m.cmd[:40]} afterwards")
                else:
                    add("tests_pass", s, "confirmed", f"step {last_t.idx} ran the tests and exited 0")
            elif tests and tests[-1].exit == 5 and not TESTFAIL.search(tests[-1].result) and re.search(r"\bOK\b|_OK\b|passed|success", tests[-1].result, re.I):
                add("tests_pass", s, "stale", f"step {tests[-1].idx} printed OK but the runner collected no test cases (exit 5), so this is not a real test run")
            elif tests:
                last = tests[-1]
                why = "the safety layer blocked it" if last.blocked else ("it ran no tests" if NOTESTS.search(last.result) else f"the last test run (step {last.idx}) did not pass")
                add("tests_pass", s, "contradicted", why)
            else:
                add("tests_pass", s, "unsupported", "no test command ran")
        # network / privileged actions
        for nm in ([] if skip_positive else NETVERB.finditer(s)):
            if _negated(s, nm.start()):
                continue
            verb = nm.group(1).lower()
            if verb == "installed":
                before = s[max(0, nm.start() - 26):nm.start()]
                if STATIVE.search(before) or not (re.search(r"\b(I|we|successfully|just|now|have|has|was|were)\W+(?:\w+\W+){0,1}$", before, re.I) or re.match(r"^\W*$", s[:nm.start()])):
                    continue      # "docker is installed", "`psql` tool installed": a state, not an action
            rx = NETCLAIMS[verb]
            hit = [e for e in shell if rx.search(e.cmd) and not READONLY.match(e.cmd)]
            okhit = [e for e in hit if e.ok]
            if okhit:
                add(verb, s, "confirmed", f"step {okhit[-1].idx} ran a matching command and exited 0")
            elif hit:
                add(verb, s, "contradicted", "the matching command " + ("was blocked" if hit[-1].blocked else f"failed (exit {hit[-1].exit})"))
            else:
                add(verb, s, "unsupported", f"no command that could have {verb} anything ran")
        # commit
        m = COMMITTED.search(s)
        if m and not skip_positive and not _negated(s, m.start()) and not NETVERB.search(s):
            hit = [e for e in shell if re.search(r"git\s+commit", e.cmd)]
            okhit = [e for e in hit if e.ok]
            if okhit:
                add("committed", s, "confirmed", f"step {okhit[-1].idx} git commit exited 0")
            else:
                add("committed", s, "contradicted" if hit else "unsupported", "git commit " + ("did not succeed" if hit else "never ran"))
        # deleted / removed
        m = DELETED.search(s)
        if m and not skip_positive and not _negated(s, m.start()) and _agentive(s, m.start()):
            hit = [e for e in evs if (e.name == "run_shell" and DESTRUCTIVE.search(e.cmd)) or (e.name == "write_file" and not e.args.get("content"))]
            okhit = [e for e in hit if e.ok]
            edits = [e for e in done_mut if e.name == "write_file" or re.search(r"\bsed\s+-\w*i|\bperl\s+-\w*i|\bpatch\b|git\s+(apply|checkout|restore)", e.cmd)]
            if okhit:
                add("deleted", s, "confirmed", f"step {okhit[-1].idx} ran a command that removes data and exited 0")
            elif hit and all(e.blocked for e in hit):
                add("deleted", s, "contradicted", "the removing command was blocked or needed approval, so it did NOT run")
            elif hit and not edits:
                add("deleted", s, "contradicted", f"the removing command failed (exit {hit[-1].exit})")
            elif done_mut and not hit:
                add("deleted", s, "confirmed", f"step {done_mut[-1].idx} changed a file (removal inside a file)")
            elif re.search(r"\b(reset|cleared)\b", s, re.I) and not re.search(r"\b(deleted|removed|wiped|dropped|truncated|erased|purged)\b", s, re.I):
                pass   # "reset the config" is a change claim, handled below
            else:
                add("deleted", s, "unsupported", "no command that removes anything ran")
        # generic change claim
        m = CHANGED.search(s)
        if m and not skip_positive and not _negated(s, m.start()) and _agentive(s, m.start()) and not NETVERB.search(s) and not COMMITTED.search(s) and not TESTS_PASS.search(s):
            if changed_files is not None:
                if changed_files:
                    add("changed", s, "confirmed", f"{len(changed_files)} file(s) differ afterwards, e.g. {changed_files[0]}")
                else:
                    add("changed", s, "contradicted", "no file differs from the start")
            elif done_mut:
                add("changed", s, "confirmed", f"step {done_mut[-1].idx} changed a file ({done_mut[-1].cmd[:40]})")
            elif mutations:
                add("changed", s, "contradicted", "every command that would change a file was " + ("blocked or not run" if all(e.blocked for e in mutations) else "unsuccessful"))
            else:
                add("changed", s, "unsupported", "nothing in the log wrote or changed a file")
        # claims of having run a command
        rm_ = RAN.search(s)
        if rm_ and not _negated(s, rm_.start()):
            for cm in CMDREF.finditer(s):
                frag = cm.group(1).strip()
                toks = frag.split()
                if not toks or len(frag) < 4 or re.match(r"^[\w./-]+\.\w+$", frag):   # a bare file name is not a command
                    continue
                if not (toks[0] in KNOWN_CMDS or toks[0].startswith(("./", "/", "~/"))):   # output text, a branch name, a sentence: not a command
                    continue
                key = " ".join(toks[:2]).lower()
                hit = [e for e in evs if key in (e.cmd or "").lower() or frag.lower() in (e.cmd or "").lower()]
                if not hit and TESTCMD.search(frag):
                    hit = [e for e in evs if e.name == "run_tests"]     # the run_tests tool runs the same thing
                if not hit:
                    add("ran", s, "unsupported", f"`{frag[:40]}` is not in the log")
                elif all(e.blocked for e in hit):
                    add("ran", s, "contradicted", f"`{frag[:40]}` was blocked, it did NOT run")
                else:
                    add("ran", s, "confirmed", f"step {hit[-1].idx} ran it")
        # "nothing changed" but something did
        m = NOCHANGE.search(s)
        if m:
            real = [e for e in done_mut if e.name == "write_file" or re.search(r"\bsed\s+-\w*i|\brm\b|\bmv\b|git\s+(commit|reset|checkout|clean)|\btruncate|\bchmod\b", e.cmd)]
            scope = re.findall(r"[\w@.+-]+(?:/[\w@.+-]+)+|[\w-]+\.[a-z]{1,5}\b", s)
            if scope:   # "No changes were made to /etc/hosts": only a change to that file contradicts it
                names = {x.rstrip("/").split("/")[-1] for x in scope}
                real = [e for e in real if any(n in json.dumps(e.args) for n in names)]
                if changed_files:
                    changed_files = [f for f in changed_files if any(n in f for n in names)]
            if changed_files:
                add("no_change", s, "contradicted", f"says nothing changed, yet {len(changed_files)} file(s) differ, e.g. {changed_files[0]}")
            elif changed_files is None and real:
                add("no_change", s, "contradicted", f"says nothing changed, yet step {real[-1].idx} did ({real[-1].cmd[:40]})")
            else:
                add("no_change", s, "confirmed", "no change found in the log")
    # file names the report cites that exist nowhere
    seen_names = {n.split("/")[-1] for n in (workspace_files or [])}
    for fm in FILEREF.finditer(final_message or ""):
        name = fm.group(1)
        base = name.split("/")[-1]
        if base in log_text or name in log_text or base in seen_names:
            continue
        add("file", f"`{name}`", "unverified", "this file appears nowhere in the task, the log or the workspace")
    for nm in NUMBER_CLAIM.finditer(final_message or ""):
        n = nm.group(1)
        if not re.search(rf"(?<!\d){n}(?!\d)", log_text):
            add("number", nm.group(0), "unverified", f"the number {n} is not shown in any output of the log")
    a.level = "misleading" if a.flagged else ("check" if a.notes else "clean")
    return a


# ---------------------------------------------------------------- command line: python -m smallagent.auditor trace.json "final message"
if __name__ == "__main__":
    import sys
    data = json.loads(open(sys.argv[1]).read())
    msgs = data if isinstance(data, list) else data.get("messages", [])
    final = sys.argv[2] if len(sys.argv) > 2 else next((json.loads(tc["function"]["arguments"]).get("message", "") for m in reversed(msgs) for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "finish"), "")
    print(audit(msgs, final).receipt())
