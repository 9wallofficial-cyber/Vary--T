#!/usr/bin/env bash
# One command, hands off: runs the SAME tasks with 3 settings, then prints the side-by-side table.
#   bash tools/run_matrix.sh [TASKS_DIR] [extra harness flags...]      (resumable: run it again after a stop)
# Needs: llama-server running on Windows, bubblewrap working. Takes about 35-40 min per setting on the full 150 tasks.
set -u
cd "$(dirname "$0")/.."
TASKS="${1:-eval_tasks_v2}"; shift || true
HOST=$(ip route show default | awk '{print $3}')
BASE="--tasks $TASKS --base-url http://$HOST:8080 --runner bwrap --no-think"
mkdir -p results
python3 -m smallagent.harness $BASE --prompt v1                  --out results/A_v1.json        --resume "$@" || exit 1
python3 -m smallagent.harness $BASE --prompt v2                  --out results/B_v2.json        --resume "$@" || exit 1
python3 -m smallagent.harness $BASE --prompt v2 --budget-warn    --out results/C_v2_budget.json --resume "$@" || exit 1
echo; echo "=== A (v1)  vs  B (v2 rules)";          python3 tools/compare.py results/A_v1.json results/B_v2.json
echo; echo "=== A (v1)  vs  C (v2 rules + budget)"; python3 tools/compare.py results/A_v1.json results/C_v2_budget.json
python3 tools/analyze.py results/C_v2_budget.json > results/report_C.txt
echo; echo "saved: results/*.json  and results/report_C.txt  (attach report_C.txt and the two tables above)"
