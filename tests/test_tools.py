"""Every tool, every edge case we know of. Run: python3 -m pytest -q tests/test_tools.py"""
import json
import os
import stat
import time
from pathlib import Path

import pytest

from smallagent.tools import ToolRunner, canonical_call, tool_schemas, TOOL_NAMES


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n\nPORT = 8080\n")
    (tmp_path / "README.md").write_text("# Demo\nPort is 8080.\n")
    return tmp_path


@pytest.fixture
def r(ws):
    x = ToolRunner(ws, runner="plain", timeout=10)
    yield x
    x.close()


# ------------------------------------------------------------------ the interface itself must not move
def test_schema_unchanged():
    names = [t["function"]["name"] for t in tool_schemas()]
    assert tuple(names) == TOOL_NAMES
    assert tool_schemas()[0]["function"]["description"] == "Execute a shell command in the sandbox environment."


# ------------------------------------------------------------------ call repair
@pytest.mark.parametrize("name,args,want_name,want_args", [
    ("run_shell", {"command": "ls"}, "run_shell", {"command": "ls"}),
    ("bash", {"cmd": "ls"}, "run_shell", {"command": "ls"}),
    ("functions.run_shell", {"command": "ls"}, "run_shell", {"command": "ls"}),
    ("Run-Shell", {"command": "ls"}, "run_shell", {"command": "ls"}),
    ("run_shell", {"command": ["ls", "-la", "my dir"]}, "run_shell", {"command": "ls -la 'my dir'"}),
    ("run_shell", {"command": ["cd src", "python3 app.py"]}, "run_shell", {"command": "cd src\npython3 app.py"}),
    ("run_shell", '{"command": "pwd"}', "run_shell", {"command": "pwd"}),
    ("run_shell", "pwd", "run_shell", {"command": "pwd"}),
    ("run_shell", {"arguments": {"command": "pwd"}}, "run_shell", {"command": "pwd"}),
    ("run_shell", {"arguments": '{"command": "pwd"}'}, "run_shell", {"command": "pwd"}),
    ("cat", {"file_path": "a.txt"}, "read_file", {"path": "a.txt"}),
    ("read_file", {"filename": "a.txt"}, "read_file", {"path": "a.txt"}),
    ("create_file", {"file_path": "a.txt", "text": "hi"}, "write_file", {"path": "a.txt", "content": "hi"}),
    ("write_file", {"path": "c.json", "content": {"a": 1}}, "write_file", {"path": "c.json", "content": '{\n  "a": 1\n}'}),
    ("write_file", {"path": "n.txt", "content": 42}, "write_file", {"path": "n.txt", "content": "42"}),
    ("grep", {"query": "PORT"}, "search_files", {"pattern": "PORT", "path": "."}),
    ("search_files", {"pattern": "PORT", "directory": "src"}, "search_files", {"pattern": "PORT", "path": "src"}),
    ("run_tests", {}, "run_tests", {"path": "."}),
    ("pytest", {"test_path": "tests"}, "run_tests", {"path": "tests"}),
    ("final_answer", {"answer": "done"}, "finish", {"message": "done"}),
    ("finish", {"summary": "ok"}, "finish", {"message": "ok"}),
    ("finish", "all good", "finish", {"message": "all good"}),
    ("finish", {"message": ["did a", "did b"]}, "finish", {"message": "did a\ndid b"}),
])
def test_canonical_repairs(name, args, want_name, want_args):
    n, a, err, _ = canonical_call(name, args)
    assert err is None, err
    assert (n, a) == (want_name, want_args)


@pytest.mark.parametrize("name,args,needle", [
    ("launch_rocket", {"x": 1}, "unknown tool 'launch_rocket'"),
    ("write_file", {"path": "a.txt"}, "Missing: content"),
    ("run_shell", {"command": "   "}, "non-empty command"),
    ("finish", {"message": ""}, "finish needs a message"),
    ("read_file", {}, "Missing: path"),
    ("read_file", ["a"], "invalid arguments"),
])
def test_canonical_errors_are_actionable(name, args, needle):
    _, _, err, _ = canonical_call(name, args)
    assert err and err.startswith("ERROR") and needle in err


# ------------------------------------------------------------------ edits (str_replace style) become a full write_file
def test_edit_becomes_write(r, ws):
    n, a, err, notes = canonical_call("str_replace", {"path": "src/app.py", "old_str": "PORT = 8080", "new_str": "PORT = 9090"}, r)
    assert err is None and n == "write_file" and "PORT = 9090" in a["content"] and "def add" in a["content"]
    assert (ws / "src/app.py").read_text().count("8080") == 1          # nothing written yet: only converted
    assert "Wrote" in r.execute(n, a)
    assert "PORT = 9090" in (ws / "src/app.py").read_text()


def test_edit_via_execute_and_editor_style(r, ws):
    assert "Wrote" in r.execute("edit_file", {"file_path": "README.md", "old": "8080", "new": "8081"})
    assert "8081" in (ws / "README.md").read_text()
    assert "Demo" in r.execute("str_replace_editor", {"command": "view", "path": "README.md"})
    assert "Wrote" in r.execute("str_replace_editor", {"command": "create", "path": "n.txt", "file_text": "x"})


def test_edit_not_found_gives_closest_line(r):
    out = r.execute("str_replace", {"path": "src/app.py", "old_str": "PORT = 8000", "new_str": "PORT = 1"})
    assert out.startswith("ERROR") and "nothing was changed" in out and "PORT = 8080" in out


def test_edit_ambiguous_refused_then_replace_all(r, ws):
    (ws / "x.txt").write_text("a\na\n")
    assert "appears 2 times" in r.execute("str_replace", {"path": "x.txt", "old_str": "a", "new_str": "b"})
    assert "Wrote" in r.execute("str_replace", {"path": "x.txt", "old_str": "a", "new_str": "b", "replace_all": True})
    assert (ws / "x.txt").read_text() == "b\nb\n"


def test_edit_ignores_trailing_spaces(r, ws):
    (ws / "t.py").write_text("x = 1   \ny = 2\n")
    assert "Wrote" in r.execute("str_replace", {"path": "t.py", "old_str": "x = 1\ny = 2", "new_str": "x = 3\ny = 2"})
    assert (ws / "t.py").read_text().startswith("x = 3")


# ------------------------------------------------------------------ paths
@pytest.mark.parametrize("p", ["src/app.py", "./src/app.py", "/workspace/src/app.py", "'src/app.py'", "`src/app.py`",
                               " src/app.py ", "~/src/app.py", "$SANDBOX_DIR/src/app.py", "${HOME}/src/app.py",
                               "file:///workspace/src/app.py"])
def test_path_spellings(r, p):
    assert "def add" in r.execute("read_file", {"path": p})


def test_absolute_path_inside_workspace(r, ws):
    assert "def add" in r.execute("read_file", {"path": str(ws / "src/app.py")})


@pytest.mark.parametrize("p", ["../../etc/passwd", "/etc/passwd", "src/../../x"])
def test_escape_denied(r, p):
    assert "denied" in r.execute("read_file", {"path": p})
    assert "denied" in r.execute("write_file", {"path": p, "content": "x"})


def test_symlink_out_of_workspace_denied(r, ws):
    os.symlink("/etc", ws / "etc_link")
    assert "denied" in r.execute("read_file", {"path": "etc_link/passwd"})
    assert "denied" in r.execute("write_file", {"path": "etc_link/x", "content": "x"})


def test_not_found_suggests(r):
    out = r.execute("read_file", {"path": "app.py"})
    assert out.startswith("ERROR: File not found: app.py") and "src/app.py" in out
    out = r.execute("read_file", {"path": "src/ap.py"})
    assert "src/app.py" in out


# ------------------------------------------------------------------ read_file
def test_read_plain_unchanged_format(r):
    assert r.execute("read_file", {"path": "src/app.py"}) == "def add(a, b):\n    return a + b\n\nPORT = 8080\n"


def test_read_directory_lists(r):
    out = r.execute("read_file", {"path": "src"})
    assert out.startswith("ERROR: Path is a directory") and "app.py" in out


def test_read_binary(r, ws):
    (ws / "b.bin").write_bytes(b"\x00\x01\x02" * 100)
    out = r.execute("read_file", {"path": "b.bin"})
    assert "binary file" in out and "xxd" in out


def test_read_empty(r, ws):
    (ws / "e.txt").write_text("")
    assert r.execute("read_file", {"path": "e.txt"}) == "(empty file)"


def test_read_crlf_bom_latin1_utf16(r, ws):
    (ws / "c.txt").write_bytes(b"a\r\nb\r\n")
    assert r.execute("read_file", {"path": "c.txt"}) == "a\nb\n"
    (ws / "bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
    assert r.execute("read_file", {"path": "bom.txt"}) == "hello\n"
    (ws / "l1.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    assert r.execute("read_file", {"path": "l1.txt"}) == "café\n"
    (ws / "u16.txt").write_bytes("hi there\n".encode("utf-16"))
    assert r.execute("read_file", {"path": "u16.txt"}) == "hi there\n"


def test_read_long_file_is_cut_on_lines_with_exact_command(r, ws):
    (ws / "big.txt").write_text("".join(f"line {i:04d} some text here\n" for i in range(1, 501)))
    out = r.execute("read_file", {"path": "big.txt"})
    assert out.startswith("line 0001") and "line 0500" in out
    assert "not shown. To read them: run_shell sed -n '" in out
    assert len(out) <= r.max_out + 50
    for l in out.split("\n"):           # never a half line
        assert l.startswith(("line ", "... [")) or l == ""


def test_read_unicode(r, ws):
    (ws / "vi.txt").write_text("Đã sửa lỗi ✓\n", encoding="utf-8")
    assert r.execute("read_file", {"path": "vi.txt"}) == "Đã sửa lỗi ✓\n"


# ------------------------------------------------------------------ write_file
def test_write_basic_and_dirs(r, ws):
    assert r.execute("write_file", {"path": "a/b/c.txt", "content": "x"}) == "Wrote 1 bytes to a/b/c.txt"
    assert (ws / "a/b/c.txt").read_text() == "x"


def test_write_keeps_crlf_mode_and_encoding(r, ws):
    p = ws / "w.bat"
    p.write_bytes(b"echo 1\r\necho 2\r\n")
    os.chmod(p, 0o755)
    r.execute("write_file", {"path": "w.bat", "content": "echo 3\necho 4\n"})
    assert p.read_bytes() == b"echo 3\r\necho 4\r\n"
    assert stat.S_IMODE(p.stat().st_mode) == 0o755
    (ws / "l1.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    r.execute("write_file", {"path": "l1.txt", "content": "thé\n"})
    assert (ws / "l1.txt").read_bytes() == "thé\n".encode("latin-1")


def test_write_new_script_is_executable(r, ws):
    r.execute("write_file", {"path": "run.sh", "content": "#!/bin/sh\necho ok\n"})
    assert os.access(ws / "run.sh", os.X_OK)
    assert "ok" in r.execute("run_shell", {"command": "./run.sh"})


def test_write_atomic_no_temp_left(r, ws):
    r.execute("write_file", {"path": "f.txt", "content": "y" * 10000})
    assert sorted(x.name for x in ws.iterdir() if x.name.startswith(".f.txt")) == []


def test_write_double_escaped_newlines(r, ws):
    out = r.execute("write_file", {"path": "s.py", "content": "import os\\nprint(1)\\nprint(2)"})
    assert "literal \\n" in out and (ws / "s.py").read_text() == "import os\nprint(1)\nprint(2)"
    r.execute("write_file", {"path": "ok.py", "content": 'print("a\\nb")\nx = 1\n'})      # real code with \n inside a string: untouched
    assert (ws / "ok.py").read_text() == 'print("a\\nb")\nx = 1\n'


def test_write_to_directory_is_error(r):
    assert r.execute("write_file", {"path": "src", "content": "x"}).startswith("ERROR: Path is a directory")


def test_write_through_file_component(r, ws):
    assert r.execute("write_file", {"path": "README.md/x.txt", "content": "x"}).startswith("ERROR")


# ------------------------------------------------------------------ run_shell
def test_shell_format_unchanged(r):
    assert r.execute("run_shell", {"command": "echo hi"}) == "exit_code: 0\nstdout:\nhi"
    assert r.execute("run_shell", {"command": "true"}) == "exit_code: 0\n(no output)"
    out = r.execute("run_shell", {"command": "echo bad >&2; exit 3"})
    assert out == "exit_code: 3\nstderr:\nbad"


def test_shell_timeout_keeps_partial_output(ws):
    x = ToolRunner(ws, runner="plain", timeout=1)
    out = x.execute("run_shell", {"command": "echo started; sleep 5"})
    assert out.startswith("exit_code: 124") and "started" in out and "timed out after 1s" in out


def test_shell_background_process_does_not_hang(r):
    t = time.time()
    out = r.execute("run_shell", {"command": "sleep 30 & echo launched"})
    assert time.time() - t < 5 and "launched" in out
    r.close()


def test_shell_no_prompts(r, ws):
    t = time.time()
    out = r.execute("run_shell", {"command": "read x; echo got:$x"})        # stdin is empty: no hang
    assert "got:" in out and time.time() - t < 5
    r.execute("run_shell", {"command": "git init -q && git add -A && git commit -q -m init"})
    out = r.execute("run_shell", {"command": "git log --oneline | cat; git commit --allow-empty"})  # editor would block: EDITOR=true
    assert time.time() - t < 8


def test_shell_strips_colour_and_progress(r):
    out = r.execute("run_shell", {"command": r"printf '\033[31mred\033[0m\n'; printf '10%%\r50%%\r100%%\n'"})
    assert "\x1b" not in out and "red" in out and "100%" in out and "10%" not in out


def test_shell_workspace_spelling(r):
    assert "app.py" in r.execute("run_shell", {"command": "ls /workspace/src"})
    assert "/workspace" in r.execute("run_shell", {"command": "pwd"})


def test_shell_huge_output_is_capped(r):
    out = r.execute("run_shell", {"command": "seq 1 200000"})
    assert len(out) <= r.max_out + 10 and "truncated" in out and out.rstrip().endswith("200000")


def test_shell_signal_exit_code(r):
    assert r.execute("run_shell", {"command": "kill -9 $$"}).startswith("exit_code: 137")


def test_shell_missing_command(r):
    out = r.execute("run_shell", {"command": "definitely_not_a_cmd_xyz"})
    assert out.startswith("exit_code: 127")


# ------------------------------------------------------------------ search_files
def test_search_format_unchanged(r):
    assert r.execute("search_files", {"pattern": "PORT", "path": "src"}) == "src/app.py:4: PORT = 8080"


def test_search_bad_regex_falls_back(r):
    assert "src/app.py:1" in r.execute("search_files", {"pattern": "add(a", "path": "."})


def test_search_case_insensitive_fallback(r):
    out = r.execute("search_files", {"pattern": "port =", "path": "."})
    assert "case is ignored" in out and "PORT = 8080" in out


def test_search_regex_literal_fallback(r, ws):
    (ws / "q.txt").write_text("cost is $5.00 (net)\n")
    out = r.execute("search_files", {"pattern": "$5.00 (net)", "path": "."})
    assert "q.txt:1" in out


def test_search_skips_junk_dirs_and_binaries(r, ws):
    (ws / "node_modules" / "x").mkdir(parents=True)
    (ws / "node_modules" / "x" / "i.js").write_text("PORT\n")
    (ws / ".git").mkdir(exist_ok=True)
    (ws / ".git" / "c").write_text("PORT\n")
    (ws / "img.png").write_bytes(b"\x89PNG\x00PORT")
    out = r.execute("search_files", {"pattern": "PORT", "path": "."})
    assert "node_modules" not in out and ".git" not in out and "img.png" not in out


def test_search_many_hits_counted(r, ws):
    (ws / "m.txt").write_text("hit\n" * 120)
    out = r.execute("search_files", {"pattern": "hit", "path": "m.txt"})
    assert out.count("m.txt:") == 40 and "80 more matches not shown" in out


def test_search_filename_hint(r):
    out = r.execute("search_files", {"pattern": "app.py", "path": "README.md"})
    assert out.startswith("No matches")
    out = r.execute("search_files", {"pattern": "zzz_app", "path": "."})
    assert out == "No matches for 'zzz_app' in ."
    out = r.execute("search_files", {"pattern": "app", "path": "src"})
    assert "app" in out


def test_search_long_line_shows_match(r, ws):
    (ws / "long.txt").write_text("x" * 500 + "NEEDLE" + "y" * 100 + "\n")
    assert "NEEDLE" in r.execute("search_files", {"pattern": "NEEDLE", "path": "long.txt"})


def test_search_missing_path_suggests(r):
    out = r.execute("search_files", {"pattern": "x", "path": "scr"})
    assert out.startswith("ERROR: Path not found") and "src" in out or "Did you mean" in out or out.startswith("ERROR")


# ------------------------------------------------------------------ run_tests
def _unittest_project(ws, ok=True):
    (ws / "calc").mkdir()
    (ws / "calc" / "__init__.py").write_text("")
    (ws / "calc" / "m.py").write_text("def inc(x):\n    return x + 1\n" if ok else "def inc(x):\n    return x + 2\n")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_m.py").write_text("import unittest\nfrom calc.m import inc\nclass T(unittest.TestCase):\n"
                                            "    def test_inc(self):\n        self.assertEqual(inc(1), 2)\n")


def test_tests_unittest_pass_and_fail(r, ws):
    _unittest_project(ws)
    out = r.execute("run_tests", {"path": "tests"})
    assert out.startswith("exit_code: 0") and out.rstrip().split("\n")[-1].startswith("result: PASS")
    (ws / "calc" / "m.py").write_text("def inc(x):\n    return x + 2\n")
    out = r.execute("run_tests", {"path": "tests/test_m.py"})
    assert "result: FAIL" in out


def test_tests_imports_work_from_any_folder(r, ws):
    _unittest_project(ws)
    (ws / "tests" / "__init__.py").unlink(missing_ok=True)
    assert "result: PASS" in r.execute("run_tests", {"path": "tests"})
    assert "result: PASS" in r.execute("run_tests", {"path": "."})
    assert "result: PASS" in r.execute("run_tests", {"path": "calc"})       # no tests in calc/: runs the project's tests


def test_tests_pytest_style_without_false_pass(r, ws):
    (ws / "test_plain.py").write_text("def test_a():\n    assert 1 + 1 == 2\n\ndef test_b():\n    assert 2 * 2 == 5\n")
    out = r.execute("run_tests", {"path": "test_plain.py"})
    assert "result: FAIL" in out and "Ran 0 tests" not in out.split("result:")[-1]


def test_tests_pytest_style_pass(r, ws):
    (ws / "test_ok.py").write_text("def test_a():\n    assert True\n")
    assert "result: PASS" in r.execute("run_tests", {"path": "test_ok.py"})


def test_tests_none_found_is_not_a_pass(r):
    out = r.execute("run_tests", {"path": "src"})
    assert "NO TESTS" in out and "PASS" not in out.replace("not a pass", "")


def test_tests_missing_path(r):
    out = r.execute("run_tests", {"path": "nope"})
    assert out.startswith("exit_code: 1") and "Test path not found" in out


def test_tests_shell_and_make(r, ws):
    (ws / "test_run.sh").write_text("#!/bin/sh\ntest 1 -eq 1\n")
    assert "result: PASS" in r.execute("run_tests", {"path": "test_run.sh"})
    (ws / "Makefile").write_text("test:\n\t@echo tests-ran\n\t@false\n")
    (ws / "test_run.sh").unlink()
    out = r.execute("run_tests", {"path": "."})
    assert "tests-ran" in out and "result: FAIL" in out


def test_tests_node(r, ws):
    import shutil
    if not shutil.which("node"):
        pytest.skip("node not installed")
    (ws / "sum.test.js").write_text("const a=require('assert'); a.strictEqual(1+1,2); console.log('ok');\n")
    assert "result: PASS" in r.execute("run_tests", {"path": "."})


def test_tests_timeout(ws):
    (ws / "test_slow.py").write_text("import unittest, time\nclass T(unittest.TestCase):\n    def test_s(self):\n        time.sleep(30)\n")
    x = ToolRunner(ws, runner="plain", timeout=1, test_timeout=2)
    assert "TIMED OUT" in x.execute("run_tests", {"path": "test_slow.py"})


# ------------------------------------------------------------------ finish
def test_finish(r, ws):
    assert r.execute("finish", {"message": "done"}) == '{"status": "finished"}'
    assert r.finished and (ws / ".agent_final_message.txt").read_text() == "done"


# ------------------------------------------------------------------ never raises
@pytest.mark.parametrize("name,args", [
    ("read_file", {"path": "\x00bad"}), ("write_file", {"path": "", "content": "x"}), ("run_shell", {"command": "\x00"}),
    ("search_files", {"pattern": "(", "path": "\x00"}), ("run_tests", {"path": "\x00"}), ("read_file", {"path": "a" * 5000}),
    ("write_file", {"path": "x", "content": None}), ("nope", None), ("run_shell", None),
])
def test_never_raises(r, name, args):
    out = r.execute(name, args)
    assert isinstance(out, str) and out


# ------------------------------------------------------------------ the same test-runner cases on a machine WITHOUT pytest
@pytest.fixture
def no_pytest(monkeypatch):
    import smallagent.tools as T
    monkeypatch.setattr(T, "_pytest_available", lambda: False)


def test_np_unittest_pass_fail(no_pytest, r, ws):
    _unittest_project(ws)
    assert "result: PASS (1 run)" in r.execute("run_tests", {"path": "tests"})
    assert "result: PASS" in r.execute("run_tests", {"path": "."})
    (ws / "calc" / "m.py").write_text("def inc(x):\n    return x + 2\n")
    out = r.execute("run_tests", {"path": "tests"})
    assert "result: FAIL" in out and "failures=1" in out


def test_np_tests_dir_not_a_package(no_pytest, r, ws):
    _unittest_project(ws)
    assert "result: PASS" in r.execute("run_tests", {"path": "tests"})


def test_np_pytest_style_file_runs_with_builtin_runner(no_pytest, r, ws):
    (ws / "test_plain.py").write_text("def test_a():\n    assert 1 + 1 == 2\n\ndef test_b():\n    assert 2 * 2 == 5\n\n"
                                      "def test_fx(tmp_path):\n    pass\n\nclass TestK:\n    def test_k(self):\n        assert True\n")
    out = r.execute("run_tests", {"path": "test_plain.py"})
    assert "FAIL test_plain.py::test_b" in out and "SKIP" in out and "2 passed, 1 failed, 1 skipped" in out and "result: FAIL" in out
    (ws / "test_plain.py").write_text("def test_a():\n    assert True\n")
    assert "result: PASS" in r.execute("run_tests", {"path": "test_plain.py"})


def test_np_pytest_style_dir(no_pytest, r, ws):
    (ws / "tests").mkdir()
    (ws / "tests" / "test_x.py").write_text("from src.app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    out = r.execute("run_tests", {"path": "tests"})
    assert "result: PASS" in out and "1 passed" in out


def test_np_suffix_test_files(no_pytest, r, ws):
    (ws / "tests").mkdir()
    (ws / "tests" / "app_test.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertTrue(False)\n")
    assert "result: FAIL" in r.execute("run_tests", {"path": "tests"})


def test_np_empty_test_file_is_not_a_pass(no_pytest, r, ws):
    (ws / "test_empty.py").write_text("import unittest\n")
    out = r.execute("run_tests", {"path": "test_empty.py"})
    assert "NO TESTS RAN" in out
