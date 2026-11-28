#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
out=experiments/adaptive_review
mkdir -p "$out"
exec 9>"$out/.campaign.lock"
flock -n 9 || exit 1
python3 -m gsm8k_review.verification.adaptive_external prepare
if [[ ! -e "$out/frozen.sha256" ]]; then
    test ! -d "$out/runs"
    sha256sum "$out"/{protocol.json,manifest.jsonl,scoring/reference.jsonl,source/SVAMP.json} \
        src/gsm8k_review/verification/{adaptive_external,adaptive_score,adaptive_vote,consensus,worksheet_score,terminal,policy}.py \
        src/gsm8k_review/{scoring,analyze}.py scripts/run_adaptive_external.sh > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum -c "$out/frozen.sha256"
"${INFER_PYTHON:-python3}" -u -m gsm8k_review.verification.adaptive_external generate
python3 -m gsm8k_review.verification.adaptive_score queue
