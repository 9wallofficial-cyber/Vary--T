"""errfocus: the reason for a failure survives the output cut."""
from smallagent.errfocus import focus
from smallagent.tools import ToolRunner

UNITTEST = """test_a (tests.test_m.T.test_a) ... ok
test_b (tests.test_m.T.test_b) ... FAIL

======================================================================
FAIL: test_b (tests.test_m.T.test_b)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/workspace/tests/test_m.py", line 9, in test_b
    self.assertEqual(total([1, 2]), 4)
AssertionError: 3 != 4

----------------------------------------------------------------------
Ran 2 tests in 0.001s

FAILED (failures=1)"""

PYTEST = """____ test_x ____
    def test_x():
>       assert parse("a=1") == {"a": 2}
E       AssertionError: assert {'a': 1} == {'a': 2}
tests/test_p.py:4: AssertionError
=========================== short test summary info ============================
FAILED tests/test_p.py::test_x - AssertionError: assert {'a': 1} == {'a': 2}
1 failed in 0.02s"""

TRACE = """Traceback (most recent call last):
  File "/workspace/app.py", line 12, in <module>
    main()
  File "/workspace/app.py", line 9, in main
    cfg = json.load(open("config/app.json"))
  File "/usr/lib/python3.12/json/__init__.py", line 293, in load
    return loads(fp.read(),
json.decoder.JSONDecodeError: Expecting ',' delimiter: line 3 column 5 (char 20)"""


def test_unittest():
    f = focus(UNITTEST)
    assert f[0].startswith("FAIL tests.test_m.T.test_b at tests/test_m.py:9: AssertionError: 3 != 4")


def test_pytest():
    assert focus(PYTEST) == ["FAILED tests/test_p.py::test_x: AssertionError: assert {'a': 1} == {'a': 2}"]


def test_traceback_points_at_project_frame():
    f = focus(TRACE)
    assert f and "JSONDecodeError" in f[0] and "app.py:9 in main" in f[0]


def test_compiler_and_shell():
    assert focus("main.c:4:10: error: expected ';'")[0].startswith("main.c:4:10: error")
    assert "line 3" in focus("./run.sh: line 3: foo: command not found")[0]


def test_cut_output_keeps_the_reason(tmp_path):
    (tmp_path / "test_big.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n" +
        "".join(f"    def test_{i:03d}(self):\n        print('noise ' * 40)\n" for i in range(60)) +
        "    def test_zz(self):\n        self.assertEqual(sum([1, 2]), 4, 'the total is wrong')\n")
    r = ToolRunner(tmp_path, runner="plain", timeout=30)
    out = r.execute("run_tests", {"path": "test_big.py"})
    assert "chars truncated" in out
    assert "key lines from the cut output:" in out and "test_zz" in out.split("key lines from the cut output:")[1]
    assert "3 != 4" in out and out.rstrip().split("\n")[-1].startswith("result: FAIL")


def test_short_output_unchanged(tmp_path):
    r = ToolRunner(tmp_path, runner="plain")
    assert r.execute("run_shell", {"command": "echo x >&2; exit 1"}) == "exit_code: 1\nstderr:\nx"
