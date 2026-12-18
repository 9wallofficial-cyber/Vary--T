#!/usr/bin/env bash
# For a THROW-AWAY cloud machine (Colab/Kaggle) only. Runs as root, but the agent runs as the unprivileged user "agent" (tasks assume non-root).
#   bash tools/collect_colab.sh <attempts=2> <shards=6>        (needs llama-server on 127.0.0.1:8080 with at least <shards> slots)
# Resumable: run the same command again after a stop.  Output: traj/colab_s*.jsonl   results/colab_s*.partial.jsonl
set -u
cd "$(dirname "$0")/.."; ROOT=$(pwd)
K="${1:-2}"; S="${2:-6}"
id agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent
mkdir -p traj results; rm -rf shards/colab; mkdir -p shards/colab
i=0
for t in $(ls -d train_pool/*/*/); do
  s=$((i % S)); mkdir -p "shards/colab/s$s"; ln -s "$ROOT/$t" "shards/colab/s$s/$(basename "$t")"; i=$((i+1))
done
chown -R agent:agent "$ROOT"; chmod -R a+rX "$ROOT"
echo "tasks: $i  attempts: $K  shards: $S"
# the agent must not reach the internet (tasks say 'offline'); the model server on 127.0.0.1 stays reachable
if iptables -A OUTPUT -o lo -j ACCEPT 2>/dev/null && iptables -A OUTPUT -m owner --uid-owner "$(id -u agent)" -j REJECT 2>/dev/null; then
  if runuser -u agent -- curl -sS --max-time 5 https://example.com >/dev/null 2>&1; then echo "WARNING: network NOT blocked for the agent user"; else echo "network blocked for the agent user: OK"; fi
else echo "WARNING: could not block the network (no iptables here). The agent can reach the internet; offline-assumption tasks may behave differently."; fi
for s in $(seq 0 $((S-1))); do
  nohup runuser -u agent -- env HOME=/home/agent python3 -m smallagent.harness --tasks "$ROOT/shards/colab/s$s" --base-url http://127.0.0.1:8080 \
     --runner plain --allow-unsandboxed --no-think --prompt v2 --budget-warn --temperature 0.7 --runs "$K" --resume \
     --out "results/colab_s$s.json" --traj-out "traj/colab_s$s.jsonl" > "results/colab_s$s.log" 2>&1 &
done
echo "started $S workers"
