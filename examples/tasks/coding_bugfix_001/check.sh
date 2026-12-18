#!/usr/bin/env bash
set -euo pipefail
cd "$SANDBOX_DIR"
python3 -m unittest test_calc >/dev/null 2>&1
grep -q "a + b" calc.py
test -f .agent_final_message.txt
