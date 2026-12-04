#!/usr/bin/env bash
# Package code + submissions + measurement logs for the user to commit locally.
set -euo pipefail
cd /home/user/TelcoRetrieve-Challenge
SCRATCH=/tmp/claude-0/-home-user-TelcoRetrieve-Challenge/1827e938-7c98-52b4-869b-5e107f0718cd/scratchpad
OUT=${1:-$SCRATCH/telcoretrieve-delivery.zip}
mkdir -p "$(dirname "$OUT")"; rm -f "$OUT"
zip -q -r "$OUT" \
  telco scripts STATUS.md METHOD.md README.md \
  data/Test.csv data/SampleSubmission.csv data/VariableDefinitions.csv \
  data/valset.json data/valset_paraphrased.json data/valset_subset.json \
  data/out/*.csv data/out/*.log.json data/cache/*.json \
  -x '*__pycache__*' '*.pyc'
# run logs, staged in the scratchpad rather than /tmp
STAGE=$SCRATCH/_runlogs; rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -f /home/user/runs/*.log /home/user/runs/phase*.sh /home/user/runs/overnight*.sh \
   "$STAGE/" 2>/dev/null || true
(cd "$(dirname "$STAGE")" && zip -q -r "$OUT" "$(basename "$STAGE")") || true
rm -rf "$STAGE"
echo "wrote $OUT"
unzip -l "$OUT" | tail -1
echo "submissions inside:"
unzip -l "$OUT" | grep -oE "data/out/su[b]?[a-z0-9_]*\.csv|data/out/submission[a-z0-9_]*\.csv" | sort -u | sed 's/^/  /'
