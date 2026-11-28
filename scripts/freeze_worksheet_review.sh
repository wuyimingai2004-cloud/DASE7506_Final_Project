#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=experiments/worksheet_review
test -s "$out/analysis/dev/summary.json"
if test -f "$out/frozen.sha256"; then
    sha256sum -c "$out/frozen.sha256"
    exit
fi
test ! -d "$out/runs/test"
sha256sum "$out"/protocol.json "$out"/manifests/{dev,test}.jsonl \
    "$out"/scoring/{dev,test}.jsonl \
    src/gsm8k_review/{analyze,prepare,scoring}.py \
    src/gsm8k_review/verification/{consensus,terminal,policy,equations,worksheet_study,worksheet_score}.py \
    scripts/{run_worksheet_review,freeze_worksheet_review}.sh > "$out/frozen.sha256.tmp"
mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
