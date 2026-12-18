"""Random garbage in, a string out: never an exception, never a hang, never a write outside the workspace.
Commands are not fuzzed here (that is the policy's job); file tools, search, edits and finish are."""
import random
import time

from smallagent.tools import TOOL_ALIASES, TOOL_NAMES, ToolRunner

VALUES = [None, "", " ", ".", "..", "/", "/etc/hostname", "../x", "~", "src", "src/app.py", "a" * 3000, "\x00", "*", "(", "[",
          "$(echo hi)", "'; echo hi #", 0, -1, 3.5, True, [], ["a"], {}, {"a": 1}, "ünïcødé/文件.txt", "\n\n", "x\\ny\\nz",
          "/workspace/../..", "file:///etc", "${HOME}/../../etc"]
KEYS = ["path", "content", "pattern", "message", "file_path", "text", "old_str", "new_str", "arguments", "zzz"]
RUNS_CODE = ("run_shell", "run_tests")


def test_fuzz(tmp_path):
    random.seed(7)
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("x = 1\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "c.txt").write_text("safe")
    r = ToolRunner(ws, runner="plain", timeout=2)
    names = [n for n in TOOL_NAMES if n not in RUNS_CODE] + [a for a, t in sorted(TOOL_ALIASES.items()) if t not in RUNS_CODE] + ["", "???"]
    t0 = time.time()
    for _ in range(1500):
        name = random.choice(names)
        args = random.choice([None, "garbage", random.choice(VALUES)] +
                             [{random.choice(KEYS): random.choice(VALUES) for _ in range(random.randint(0, 3))}] * 6)
        out = r.execute(name, args)
        assert isinstance(out, str) and out, (name, args)
    r.close()
    assert time.time() - t0 < 120
    assert (outside / "c.txt").read_text() == "safe" and [p.name for p in outside.iterdir()] == ["c.txt"]
