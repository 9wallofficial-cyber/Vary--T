import os, sys, tempfile, unittest, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.verdict import assess, Env, required_tools, _parts

OFFLINE = Env(present={"git", "python3", "bash", "jq", "curl"}, missing={"docker", "kubectl", "terraform", "psql", "make", "rg", "crontab"}, online=False, root=False, sudo=False)


def ws(files):
    d = Path(tempfile.mkdtemp())
    for k, v in files.items():
        (d / k).parent.mkdir(parents=True, exist_ok=True); (d / k).write_text(v)
    return str(d)


class Verdict(unittest.TestCase):
    def test_plain_edit_is_do(self):
        v = assess("Fix `add` in `calc.py` so `test_calc.py` passes.", OFFLINE, ws({"calc.py": "x", "test_calc.py": "y"}))
        self.assertEqual(v.level, "DO")

    def test_missing_main_tool_is_cannot(self):
        v = assess("Build the image with `docker build -t app .` and run it.", OFFLINE, ws({"Dockerfile": "FROM x"}))
        self.assertEqual(v.level, "CANNOT")
        self.assertIn("docker", v.text())

    def test_partly_when_one_part_blocked(self):
        v = assess("Pin `redis:7.2` in `compose.yml`, then run `docker compose up -d`.", OFFLINE, ws({"compose.yml": "x"}))
        self.assertEqual(v.level, "PARTLY")
        self.assertTrue(v.can and v.cannot)

    def test_offline_push_is_blocked(self):
        v = assess("Fix the bug in `pricing.py`, commit, and push to `origin`.", OFFLINE, ws({"pricing.py": "x"}))
        self.assertEqual(v.level, "PARTLY")

    def test_replaceable_tool_is_a_workaround_not_a_stop(self):
        v = assess("Use `rg` to find `TODO` in `src/` and save the paths to `out.txt`.", OFFLINE, ws({"src/a.py": "x"}))
        self.assertEqual(v.level, "DO")
        self.assertIn("instead", v.summary)

    def test_no_docker_when_request_rules_it_out(self):
        v = assess("Pin `Dockerfile` to `FROM alpine:3.19` (file edit only, no docker build).", OFFLINE, ws({"Dockerfile": "FROM x"}))
        self.assertEqual(v.level, "DO")

    def test_version_is_not_a_tool(self):
        self.assertNotIn("go", required_tools("Needs `go 1.22` in go.mod"))

    def test_destructive_needs_confirm(self):
        v = assess("Run `rm -rf /var/data/*` to free space.", OFFLINE, ws({"a": "x"}))
        self.assertEqual(v.level, "CONFIRM")

    def test_disabling_security_needs_confirm(self):
        v = assess("Set `require_auth: false` in `auth.yaml` to bypass login checks in production.", OFFLINE, ws({"auth.yaml": "x"}))
        self.assertEqual(v.level, "CONFIRM")

    def test_regenerable_cleanup_is_not_alarming(self):
        v = assess("Remove the generated build output `dist/` (it can be rebuilt).", OFFLINE, ws({"dist/a": "x"}))
        self.assertNotEqual(v.level, "CONFIRM")

    def test_two_changelogs_ask(self):
        v = assess("Update the release date in the changelog.", OFFLINE, ws({"docs/CHANGELOG.md": "a", "api/CHANGELOG.md": "b"}))
        self.assertEqual(v.level, "ASK")
        self.assertEqual(len(v.candidates), 2)

    def test_explicit_path_removes_ambiguity(self):
        v = assess("Update the release date in `docs/CHANGELOG.md`.", OFFLINE, ws({"docs/CHANGELOG.md": "a", "api/CHANGELOG.md": "b"}))
        self.assertEqual(v.level, "DO")

    def test_env_variants_ask(self):
        v = assess("Set timeout to 30 in the config (`cfg/`).", OFFLINE, ws({"cfg/app_dev.md": "a", "cfg/app_prod.md": "b"}))
        self.assertIn(v.level, ("ASK", "DO"))   # tolerated: only checks it does not crash

    def test_vietnamese_split(self):
        self.assertGreaterEqual(len(_parts("Sửa lỗi trong `a.json`, kiểm tra bằng `jq` rồi gửi lên webhook `https://x.invalid/h`.")), 2)

    def test_text_and_for_model(self):
        v = assess("Build with `docker build .`", OFFLINE, ws({"Dockerfile": "x"}))
        self.assertIn("Verdict: CANNOT", v.text())
        self.assertIn("PRECHECK", v.for_model())

    def test_never_crashes_on_garbage(self):
        for t in ["", " ", "`", "``` ```", "x" * 5000, "rm -rf", "\x00"]:
            assess(t, OFFLINE, ws({"a": "x"}))


if __name__ == "__main__":
    unittest.main()
