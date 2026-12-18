#!/usr/bin/env bash
# Collect training attempts: runs the BEST setting (prompt v2 + step budget) on a pool of tasks, several attempts each, in parallel.
#   bash tools/collect.sh <pool_name> [attempts=4] [shards=4]
# <pool_name> = a folder name inside train_pool/ (or "all" for every delivery). Resumable: run the same command again after a stop.
# Needs llama-server started with parallel slots, e.g.  -c 32768 -np 4   (see README line printed below).
# Output: traj/<pool_name>.jsonl  (every attempt as a trajectory, verified = passed check.sh)   results/collect_<pool_name>_*.json
set -u
cd "$(dirname "$0")/.."
POOL="${1:?usage: bash tools/collect.sh <pool_name|all> [attempts] [shards]}"; K="${2:-4}"; S="${3:-4}"
HOST=$(ip route show default | awk '{print $3}')
mkdir -p traj results "shards/$POOL"
rm -rf "shards/$POOL"; mkdir -p "shards/$POOL"
i=0
if [ "$POOL" = all ]; then SRC=$(ls -d train_pool/*/*/); else SRC=$(ls -d train_pool/$POOL/*/); fi
for t in $SRC; do
  s=$((i % S)); mkdir -p "shards/$POOL/s$s"; ln -s "$(pwd)/$t" "shards/$POOL/s$s/$(basename "$t")"; i=$((i+1))
done
echo "tasks: $i   attempts each: $K   parallel shards: $S   (server must have at least $S slots: -np $S)"
pids=""
for s in $(seq 0 $((S-1))); do
  python3 -m smallagent.harness --tasks "shards/$POOL/s$s" --base-url "http://$HOST:8080" --runner bwrap --no-think \
     --prompt v2 --budget-warn --temperature 0.7 --runs "$K" --resume \
     --out "results/collect_${POOL}_s$s.json" --traj-out "traj/${POOL}_s$s.jsonl" > "results/collect_${POOL}_s$s.log" 2>&1 &
  pids="$pids $!"
done
echo "started shards (pids:$pids). Watching progress; Ctrl+C stops safely, run the same command again to continue."
while kill -0 $pids 2>/dev/null; do
  sleep 60; echo "$(date +%H:%M) done runs: $(cat results/collect_${POOL}_s*.partial.jsonl 2>/dev/null | wc -l) of $((i*K))   passed: $(cat results/collect_${POOL}_s*.partial.jsonl 2>/dev/null | grep -c '"passed": true')"
done
cat traj/${POOL}_s*.jsonl > "traj/${POOL}.jsonl"
echo "finished. attempts: $(wc -l < traj/${POOL}.jsonl)   verified: $(grep -c '"verified": true' traj/${POOL}.jsonl)   -> traj/${POOL}.jsonl"
