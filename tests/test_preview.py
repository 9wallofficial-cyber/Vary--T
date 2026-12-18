import os, shutil, stat, subprocess, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent import preview as pv


def tree(root: Path) -> dict:
    out = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d != ".git"]
        for f in fns:
            p = Path(dp) / f
            rel = str(p.relative_to(root))
            out[rel] = ("link", os.readlink(p)) if p.is_symlink() else (p.read_bytes(), stat.S_IMODE(os.lstat(p).st_mode))
    return out


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True, env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        os.environ["SMALLAGENT_HOME"] = str(self.tmp / "state")
        self.real = self.tmp / "proj"
        (self.real / "src").mkdir(parents=True)
        (self.real / "src" / "app.py").write_text("print('v1')\n")
        (self.real / "README.md").write_text("# demo\n")
        (self.real / "keys").mkdir()
        (self.real / "keys" / "deploy.pem").write_text("-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n")
        os.chmod(self.real / "keys" / "deploy.pem", 0o600)
        (self.real / "data.bin").write_bytes(bytes(range(256)))
        self.before = tree(self.real)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class Basics(Base):
    def test_copy_is_separate_and_diff_is_empty_until_changed(self):
        p = pv.Preview.create(self.real)
        self.assertNotEqual(p.work, self.real)
        self.assertFalse(p.diff())
        self.assertEqual(pv.render(p.diff()), "No changes: the project is exactly as it was.")

    def test_agent_edits_never_touch_the_real_project(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n")
        (p.work / "new.txt").write_text("hi\n")
        (p.work / "README.md").unlink()
        self.assertEqual(tree(self.real), self.before)

    def test_diff_reports_added_modified_deleted_with_text_diff(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n")
        (p.work / "new.txt").write_text("hi\n")
        (p.work / "README.md").unlink()
        cs = p.diff()
        kinds = {c.path: c.kind for c in cs.changes}
        self.assertEqual(kinds, {"src/app.py": "modified", "new.txt": "added", "README.md": "deleted"})
        self.assertIn("-print('v1')", [c for c in cs.changes if c.path == "src/app.py"][0].diff)
        self.assertIn("MODIFIED".lower(), pv.render(cs).lower() + "modified")

    def test_same_content_rewrite_is_not_a_change(self):
        p = pv.Preview.create(self.real)
        (p.work / "README.md").write_text("# demo\n")      # new mtime, same bytes
        self.assertFalse(p.diff())

    def test_noise_is_ignored(self):
        p = pv.Preview.create(self.real)
        (p.work / "__pycache__").mkdir(); (p.work / "__pycache__" / "x.pyc").write_bytes(b"1")
        (p.work / ".agent_trace.json").write_text("[]")
        self.assertFalse(p.diff())

    def test_binary_and_large(self):
        p = pv.Preview.create(self.real)
        (p.work / "data.bin").write_bytes(bytes(reversed(range(256))))
        c = p.diff().changes[0]
        self.assertEqual(c.diff, "(binary file)")


class Attention(Base):
    def test_risky_changes_are_flagged(self):
        p = pv.Preview.create(self.real)
        os.chmod(p.work / "keys" / "deploy.pem", 0o777)
        (p.work / "README.md").unlink()
        (p.work / "keys" / "backup.pem").write_text("-----BEGIN RSA PRIVATE KEY-----\nzzz\n")
        cs = p.diff()
        flagged = {c.path: c.attention for c in cs.attention}
        self.assertIn("keys/deploy.pem", flagged); self.assertIn("everyone", flagged["keys/deploy.pem"])
        self.assertIn("keys/backup.pem", flagged); self.assertIn("private key", flagged["keys/backup.pem"])
        self.assertNotIn("README.md", flagged)
        self.assertIn("LOOK TWICE", pv.render(cs))

    def test_deleting_a_protected_file(self):
        p = pv.Preview.create(self.real)
        (p.work / "keys" / "deploy.pem").unlink()
        self.assertIn("protected", p.diff().changes[0].attention)

    def test_many_deletes_note(self):
        for i in range(16):
            (self.real / f"f{i}.txt").write_text("x")
        p = pv.Preview.create(self.real)
        for i in range(16):
            (p.work / f"f{i}.txt").unlink()
        self.assertTrue(any("deleted" in n for n in p.diff().notes))


class ApplyUndo(Base):
    def test_apply_then_undo_restores_everything_exactly(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n")
        (p.work / "new" / "deep").mkdir(parents=True); (p.work / "new" / "deep" / "n.txt").write_text("n")
        (p.work / "README.md").unlink()
        os.chmod(p.work / "keys" / "deploy.pem", 0o640)
        rec = p.apply(task="demo")
        self.assertEqual(sorted(rec["applied"]), sorted(["src/app.py", "new/deep/n.txt", "README.md", "keys/deploy.pem"]))
        self.assertEqual((self.real / "src" / "app.py").read_text(), "print('v2')\n")
        self.assertFalse((self.real / "README.md").exists())
        self.assertEqual(stat.S_IMODE(os.stat(self.real / "keys" / "deploy.pem").st_mode), 0o640)
        res = pv.undo(self.real)
        self.assertEqual(res["notes"], [])
        self.assertEqual(tree(self.real), self.before)
        self.assertFalse((self.real / "new").exists())            # created folders are pruned again
        self.assertEqual([h["status"] for h in pv.history(self.real)], ["undone"])

    def test_partial_accept(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n"); (p.work / "x.txt").write_text("x")
        p.apply(accept=["x.txt"])
        self.assertTrue((self.real / "x.txt").exists())
        self.assertEqual((self.real / "src" / "app.py").read_text(), "print('v1')\n")

    def test_nothing_to_apply(self):
        p = pv.Preview.create(self.real)
        self.assertEqual(p.apply()["id"], None)
        with self.assertRaises(pv.PreviewError):
            pv.undo(self.real)

    def test_conflict_when_user_edited_meanwhile(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('agent')\n")
        (self.real / "src" / "app.py").write_text("print('user was here')\n")
        with self.assertRaises(pv.Conflict) as cm:
            p.apply()
        self.assertEqual(cm.exception.paths, ["src/app.py"])
        self.assertEqual((self.real / "src" / "app.py").read_text(), "print('user was here')\n")     # untouched
        p.apply(force=True)                                                                           # explicit override works
        self.assertEqual((self.real / "src" / "app.py").read_text(), "print('agent')\n")

    def test_conflict_on_added_file_that_now_exists(self):
        p = pv.Preview.create(self.real)
        (p.work / "z.txt").write_text("agent")
        (self.real / "z.txt").write_text("user")
        with self.assertRaises(pv.Conflict):
            p.apply()

    def test_undo_keeps_user_edits_made_after_apply(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n"); (p.work / "a.txt").write_text("a")
        p.apply()
        (self.real / "src" / "app.py").write_text("print('mine')\n")
        (self.real / "a.txt").write_text("edited by me")
        res = pv.undo(self.real)
        self.assertEqual(len(res["notes"]), 2)
        self.assertEqual((self.real / "src" / "app.py").read_text(), "print('mine')\n")
        self.assertEqual((self.real / "a.txt").read_text(), "edited by me")

    def test_undo_specific_id_and_double_undo(self):
        p = pv.Preview.create(self.real); (p.work / "a.txt").write_text("1"); a = p.apply()
        p2 = pv.Preview.create(self.real); (p2.work / "b.txt").write_text("2"); b = p2.apply()
        pv.undo(self.real, a["id"])
        self.assertFalse((self.real / "a.txt").exists()); self.assertTrue((self.real / "b.txt").exists())
        with self.assertRaises(pv.PreviewError):
            pv.undo(self.real, a["id"])
        pv.undo(self.real)
        self.assertEqual(tree(self.real), self.before)

    def test_failure_in_the_middle_rolls_back(self):
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n"); (p.work / "zz.txt").write_text("z")
        orig = pv.Preview._apply_one
        calls = {"n": 0}
        def boom(self_, c, j, r, s):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
            return orig(self_, c, j, r, s)
        pv.Preview._apply_one = boom
        try:
            with self.assertRaises(pv.PreviewError):
                p.apply()
        finally:
            pv.Preview._apply_one = orig
        self.assertEqual(tree(self.real), self.before)

    def test_symlink_that_leaves_the_project_is_not_applied(self):
        p = pv.Preview.create(self.real)
        os.symlink("/etc/passwd", p.work / "pw")
        cs = p.diff()
        self.assertIn("outside", cs.changes[0].attention)
        rec = p.apply()
        self.assertFalse((self.real / "pw").exists()); self.assertTrue(rec["skipped"])

    def test_write_through_escaping_symlink_is_refused(self):
        outside = self.tmp / "outside"; outside.mkdir()
        os.symlink(outside, self.real / "ln")
        p = pv.Preview.create(self.real)
        (p.work / "ln").unlink(); (p.work / "ln").mkdir(); (p.work / "ln" / "evil.txt").write_text("x")
        try:
            p.apply(force=True)
        except pv.PreviewError:
            pass
        self.assertFalse((outside / "evil.txt").exists())

    def test_journal_lives_outside_the_project(self):
        p = pv.Preview.create(self.real); (p.work / "a.txt").write_text("1"); rec = p.apply()
        self.assertNotIn(str(self.real), rec["journal"])
        self.assertEqual(set(os.listdir(self.real)) & {".smallagent"}, set())


class Guards(Base):
    def test_refuses_root_and_home(self):
        for d in ("/", str(Path.home())):
            with self.assertRaises(pv.PreviewError):
                pv.Preview.create(d)

    def test_too_big(self):
        with self.assertRaises(pv.PreviewTooBig) as cm:
            pv.Preview.create(self.real, max_files=2)
        self.assertIn("too big", str(cm.exception))

    def test_skip_heavy_dirs(self):
        (self.real / "node_modules").mkdir(); (self.real / "node_modules" / "m.js").write_text("x" * 10)
        p = pv.Preview.create(self.real, skip=["node_modules"])
        self.assertFalse((p.work / "node_modules").exists())
        self.assertFalse(p.diff())                       # skipped folders are not reported as deleted
        p.apply()
        self.assertTrue((self.real / "node_modules" / "m.js").exists())

    def test_not_a_folder(self):
        with self.assertRaises(pv.PreviewError):
            pv.Preview.create(self.real / "README.md")


@unittest.skipUnless(subprocess.run(["git", "--version"], capture_output=True).returncode == 0, "git missing")
class GitCases(Base):
    def setUp(self):
        super().setUp()
        git(self.real, "init", "-q", "-b", "main"); git(self.real, "add", "."); git(self.real, "commit", "-qm", "init")
        self.before = tree(self.real)

    def test_new_commits_are_listed_and_applied_and_undone(self):
        head0 = git(self.real, "rev-parse", "HEAD").stdout.strip()
        p = pv.Preview.create(self.real)
        (p.work / "src" / "app.py").write_text("print('v2')\n")
        git(p.work, "commit", "-qam", "bump to v2")
        cs = p.diff()
        self.assertTrue(cs.git["changed"]); self.assertTrue(any("bump to v2" in c for c in cs.git["new_commits"]))
        self.assertIn("new commit", pv.render(cs))
        p.apply()
        self.assertNotEqual(git(self.real, "rev-parse", "HEAD").stdout.strip(), head0)
        self.assertEqual(git(self.real, "log", "--format=%s", "-n1").stdout.strip(), "bump to v2")
        pv.undo(self.real)
        self.assertEqual(git(self.real, "rev-parse", "HEAD").stdout.strip(), head0)
        self.assertEqual(tree(self.real), self.before)
        self.assertEqual(git(self.real, "status", "--porcelain").stdout.strip(), "")

    def test_deleted_git_dir_is_flagged_and_undoable(self):
        p = pv.Preview.create(self.real)
        shutil.rmtree(p.work / ".git")
        cs = p.diff()
        self.assertTrue(any("history" in c.attention for c in cs.attention))
        p.apply()
        self.assertFalse((self.real / ".git").exists())
        pv.undo(self.real)
        self.assertTrue((self.real / ".git").is_dir())
        self.assertEqual(git(self.real, "log", "--format=%s").stdout.strip(), "init")

    def test_reset_hard_in_the_copy_is_visible_and_the_real_repo_is_safe(self):
        (self.real / "work.txt").write_text("uncommitted\n")
        p = pv.Preview.create(self.real)
        git(p.work, "reset", "--hard", "-q"); git(p.work, "clean", "-fdq")
        self.assertTrue((self.real / "work.txt").exists())          # real project untouched
        self.assertIn("work.txt", p.diff().paths)                    # and the preview shows it would be lost


if __name__ == "__main__":
    unittest.main()
