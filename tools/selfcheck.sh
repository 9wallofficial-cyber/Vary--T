#!/usr/bin/env bash
# Run this after EVERY batch of 100 tasks. Usage: bash tools/selfcheck.sh <tasks_dir>
# 1) strict validation  2) near-duplicates  3) counts.  Fix or delete everything it complains about; do not report numbers it did not print.
set -u
cd "$(dirname "$0")/.."
D="${1:?usage: bash tools/selfcheck.sh <tasks_dir>}"
echo "== 1. validator (strict)"; python3 tools/validate_tasks.py "$D" --require-fixtures | tee /tmp/validation_last.txt | grep -E "FAIL|    - |validated" | head -60
echo "== 2. near-duplicates inside this pool"; python3 tools/dedupe.py "$D" --max 0.6 --max-per-family 12 | tail -25
echo "== 3. counts"; python3 tools/pack_report.py "$D"
echo "(copy the validator line and these counts into REPORT.md)"
