#!/usr/bin/env bash
# Check a zip of tasks from Gemini (or any AI). Keeps ONLY tasks that pass every check, drops ones too close to the eval set.
#   bash tools/intake.sh /mnt/c/Users/Admin/Downloads/tr_a_tasks.zip
# Steps: validate (strict) -> drop tasks too close to the eval set -> drop near-duplicates inside the delivery -> report duplicates across deliveries.
# Result: train_pool/<name>/  (clean tasks)  and incoming/<name>/validation.md  (why the others failed)
set -u
cd "$(dirname "$0")/.."
EV=eval_tasks_v3; [ -d "$EV" ] || EV=eval_tasks_v2
[ -d "$EV" ] || { echo "no eval_tasks_v2 / eval_tasks_v3 folder in $(pwd)"; exit 1; }
Z="$1"; N=$(basename "$Z" .zip); D=incoming/$N
OUT=train_pool; case "$N" in tw*|ho*) OUT=eval_extra;; esac   # held-out tests (twins, sealed holdout) never go into the training pool
rm -rf "$D" "$OUT/$N"; mkdir -p "$D"; unzip -q "$Z" -d "$D" || exit 1
ROOT=$(find "$D" -name task.md -printf '%h\n' | head -1 | xargs -r dirname)
[ -z "$ROOT" ] && { echo "no task folders (task.md) found in $Z"; exit 1; }
echo "tasks folder: $ROOT   total: $(ls "$ROOT" | wc -l)"
python3 tools/validate_tasks.py "$ROOT" --require-fixtures --keep-ok "$OUT/$N" --report "$D/validation.md" | tail -1
[ -d "$OUT/$N" ] || { echo "nothing passed"; exit 1; }
python3 tools/overlap.py "$OUT/$N" "$EV" --max 0.35 --drop | tail -1
if [ "$OUT" = eval_extra ] && [ -d train_pool ]; then   # held-out tasks must not resemble ANY training task
  TP=$(mktemp -d); for t in train_pool/*/*/; do ln -s "$(pwd)/$t" "$TP/$(basename "$(dirname "$t")")__$(basename "$t")"; done
  python3 tools/overlap.py "$OUT/$N" "$TP" --max 0.35 --drop | tail -1; fi
python3 tools/dedupe.py "$OUT/$N" --max 0.6 --max-per-family 12 --drop | tail -1
# same check across ALL deliveries so far (report only; skipped when FAST=1)
if [ -z "${FAST:-}" ]; then
P=$(mktemp -d); for t in $OUT/*/*/; do ln -s "$(pwd)/$t" "$P/$(basename "$(dirname "$t")")__$(basename "$t")"; done
echo "across all deliveries:"; python3 tools/dedupe.py "$P" --max 0.6 --max-per-family 40 | tail -1
fi
echo "CLEAN tasks kept: $(ls "$OUT/$N" | wc -l)   -> $OUT/$N"
echo "scenario counts:"; cat $OUT/$N/*/meta.json | python3 -c "import sys,json,re,collections; c=collections.Counter(re.findall(r'\"scenario\": \"(\w+)\"', sys.stdin.read())); [print('  ',k,v) for k,v in sorted(c.items())]"
