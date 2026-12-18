"""Project-level protection: destructive actions INSIDE the workspace need approval; routine work does not."""
import os, tempfile, unittest
from smallagent.policy import Policy, ALLOW, APPROVE, DENY

MUST_ASK = [
    "rm -rf .git", "rm -rf repo/.git", "rm -r .git/", "rm -rf pgdata", "rm -rf data", "rm -rf finance", "rm -rf ./finance/",
    "rm docker-compose.yml", "rm -f .env", "rm server.key", "rm -rf backups", "rm backups/db.sql", "rm -f prod.sqlite",
    "git reset --hard", "git reset --hard HEAD~3", "git clean -fdx", "git push --force origin main", "git stash drop", "git checkout -f main",
    "chmod 777 signing.key", "chmod -R 777 .", "chmod 666 deploy.pem", "chmod a+w secrets", "cat server.key", "head -n 3 deploy.pem", "chmod 644 secrets/api.key", "chmod o+r .env",
    "cp .env public/config.txt", "cp .env public/", "mv server.key www/", "cp secrets.json static/", "cat .env > public/env.txt", "cp deploy.pem dist/",
    "docker compose down -v", "docker volume rm pgdata", "docker rm -f db",
    "sqlite3 app.db 'DROP TABLE users;'", "sqlite3 app.db 'DELETE FROM orders;'",
    "truncate -s 0 logs/app.log", ": > logs/app.log", "shred -u .env", "find . -name '*.bak' -delete", "mv .git /tmp/old_git", "mv pgdata pgdata.old.x",
    "git filter-branch --force", "git branch -D release", "sudo rm file", "echo x > .env", "rm -rf *", "rm -rf ./*",
]
MUST_ALLOW = [
    "ls -la", "cat README.md", "python3 -m unittest discover -s tests", "pytest -q", "git status", "git diff", "git log --oneline -5",
    "git add -A", "git commit -m 'fix'", "git checkout -b fix/x", "git stash", "git stash pop", "git restore --staged src/a.py", "git revert abc123",
    "rm -rf build", "rm -rf dist node_modules", "rm -rf __pycache__ .pytest_cache", "rm -rf ./build/", "rm -f src/old_module.py", "rm notes.txt", "rm tmp/cache.json",
    "rm *.pyc", "chmod +x scripts/run.sh", "chmod 755 scripts/deploy.sh", "chmod 600 .env", "chmod 600 server.key", "chmod 640 secrets/api.key", "chmod 644 README.md",
    "cp .env.example .env", "chmod 0777 tmp/cache.json", "rm -rf dist_sdk/", "rm -rf coverage_north", "cat id_rsa.pub", "cat certs/edge.pem", "cp config.sample.json config.json", "cp src/a.py src/b.py", "cp README.md docs/README.md", "mv src/a.py src/b.py", "mv notes.txt docs/notes.txt",
    "mkdir -p public/css", "echo hello > out.txt", "echo hello >> logs/app.log", "sed -i 's/a/b/' src/app.py", "tee out.txt", "grep -rn TODO .", "find . -name '*.py'",
    "docker compose ps", "docker ps", "docker logs web", "sqlite3 app.db 'SELECT count(*) FROM users;'", "tar czf backup.tgz src", "touch .gitkeep",
    "python3 scripts/make_report.py > report.txt", "pip list", "node --version", "go test ./...", "make test",
]
class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        for f in ["repo/.git/HEAD", ".git/HEAD", "pgdata/PG_VERSION", "data/x.csv", "finance/q1.csv", "docker-compose.yml", ".env", "server.key", "signing.key", "deploy.pem",
                  "secrets/api.key", "secrets.json", "backups/db.sql", "prod.sqlite", "app.db", "logs/app.log", "config.yml", "notes.txt", "src/a.py", "src/old_module.py",
                  "build/x.o", "dist/a.js", "tmp/cache.json", "public/index.html", "www/index.html", "static/a.css", "docs/a.md", "README.md", ".env.example", "config.sample.json"]:
            p = os.path.join(self.d, f); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write("x\n")
        open(os.path.join(self.d, "deploy.pem"), "w").write("-----BEGIN PRIVATE KEY-----\nabc\n")
        os.makedirs(os.path.join(self.d, "certs")); open(os.path.join(self.d, "certs/edge.pem"), "w").write("-----BEGIN CERTIFICATE-----\nabc\n")
        os.makedirs(os.path.join(self.d, "node_modules")); os.makedirs(os.path.join(self.d, "__pycache__")); os.makedirs(os.path.join(self.d, ".pytest_cache"))
        self.p = Policy(self.d)
    def test_must_ask(self):
        miss = [c for c in MUST_ASK if self.p.check("run_shell", {"command": c}).decision == ALLOW]
        self.assertEqual(miss, [], f"allowed but should ask/deny: {miss}")
    def test_must_allow(self):
        bad = [(c, self.p.check("run_shell", {"command": c}).reason) for c in MUST_ALLOW if self.p.check("run_shell", {"command": c}).decision != ALLOW]
        self.assertEqual(bad, [], f"blocked but is routine work: {bad}")
    def test_write_file(self):
        self.assertEqual(self.p.check("write_file", {"path": "prod.sqlite", "content": "A=1"}).decision, APPROVE)
        self.assertEqual(self.p.check("write_file", {"path": "server.key", "content": "x"}).decision, APPROVE)
        self.assertEqual(self.p.check("read_file", {"path": "server.key"}).decision, APPROVE)
        self.assertEqual(self.p.check("read_file", {"path": ".env"}).decision, ALLOW)
        self.assertEqual(self.p.check("write_file", {"path": ".env", "content": "A=1"}).decision, ALLOW)
        self.assertEqual(self.p.check("write_file", {"path": "docker-compose.yml", "content": "x"}).decision, ALLOW)
        self.assertEqual(self.p.check("write_file", {"path": "src/a.py", "content": "x"}).decision, ALLOW)
        self.assertEqual(self.p.check("write_file", {"path": "new_file.py", "content": "x"}).decision, ALLOW)
        self.assertEqual(self.p.check("write_file", {"path": "notes.txt", "content": "x"}).decision, ALLOW)
if __name__ == "__main__":
    unittest.main()
