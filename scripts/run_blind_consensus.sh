#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=experiments/blind_consensus
mkdir -p "$out/logs"
exec 9>"$out/logs/campaign.lock"
flock -n 9 || exit 1
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
trap 'echo "failed at line $LINENO" > "$out/logs/status"' ERR
python3 -m gsm8k_review.verification.consensus prepare
if [[ ! -f "$out/frozen.sha256" ]]; then
    sha256sum src/gsm8k_review/verification/{consensus,policy,terminal}.py src/gsm8k_review/scoring.py "$out"/{manifest.jsonl,protocol.json} > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum -c "$out/frozen.sha256"
echo "running inference" > "$out/logs/status"
"${INFER_PYTHON:-python3}" -u -m gsm8k_review.verification.consensus run
python3 -m gsm8k_review.verification.consensus score
echo "inference and strict scoring complete" > "$out/logs/status"
