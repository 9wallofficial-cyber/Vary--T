# Security

Vary-T runs shell commands on behalf of a language model. It is designed to be careful, and you should still treat it
like any tool that can change files.

## How it protects you

- **Policy before every call** (`smallagent/policy.py`): each tool call is allowed, sent to you for approval, or denied
  before it runs. Destructive commands, writes outside the project, credential access, network exfiltration patterns
  and similar are denied or need approval.
- **Sandbox** (`--runner bwrap`, the default where bubblewrap works): the agent sees only its work folder.
- **A copy, not your project** (`smallagent run`): changes are shown as a diff with a "look twice" list (secrets,
  `.env`, deleted `.git`, symlinks leaving the project) and applied only if you say yes; `undo` takes them back.
- **Secrets are redacted** from tool output before the model sees them (`smallagent/redact.py`).
- **Honest reports**: the prove-it gate and the auditor stop "done" claims the run does not support.

## What you should do

- Keep the sandbox on. **Never** use `--allow-unsandboxed` (or `--runner plain` on real files) outside a throw-away
  machine with nothing personal on it.
- Do not give the agent credentials it does not need. It works offline by design.
- Review the diff before applying. The model can be wrong even when it is confident.
- On rented GPU machines: no personal logins, no API keys, delete the machine afterwards.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting on this
repository (Security tab → "Report a vulnerability"), with steps to reproduce. You will get an answer as soon as
possible.
