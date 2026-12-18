import os, sys, tempfile, unittest, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smallagent.recon import recon

G = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "PATH": os.environ["PATH"], "HOME": "/tmp"}


def sh(d, *a):
    subprocess.run(a, cwd=d, env=G, check=True, capture_output=True)


class Recon(unittest.TestCase):
    def mk(self, git=True):
        d = Path(tempfile.mkdtemp())
        (d / "calc.py").write_text("x = 1\n"); (d / "test_calc.py").write_text("import unittest\n")
        (d / ".env").write_text("K=1\n"); (d / "data").mkdir(); (d / "data" / "a.csv").write_text("a\n")
        if git:
            sh(d, "git", "init", "-q"); sh(d, "git", "add", "-A"); sh(d, "git", "commit", "-qm", "first")
        return d

    def test_clean_repo(self):
        r = recon(self.mk())
        t = r.text()
        self.assertIn("git tree is clean", t); self.assertIn("python3 -m unittest test_calc", t); self.assertIn(".env", t); self.assertIn("data/", t)
        self.assertLessEqual(len(t), 900)

    def test_unsaved_work_is_flagged(self):
        d = self.mk(); (d / "calc.py").write_text("x = 2\n"); (d / "new.txt").write_text("n")
        r = recon(d)
        self.assertTrue(r.unsaved_work)
        self.assertIn("UNSAVED WORK", r.text())

    def test_not_git(self):
        self.assertIn("no undo", recon(self.mk(git=False)).text())

    def test_no_tests_says_so(self):
        d = Path(tempfile.mkdtemp()); (d / "a.txt").write_text("x")
        self.assertIn("do not claim tests passed", recon(d).text())

    def test_stash_is_reported(self):
        d = self.mk(); (d / "calc.py").write_text("x = 3\n"); sh(d, "git", "stash")
        self.assertIn("stash", recon(d).text())


if __name__ == "__main__":
    unittest.main()
