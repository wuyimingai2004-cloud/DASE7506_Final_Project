#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=experiments/evidence_review
mkdir -p "$out/terminal"
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
model_dir=${1:?Pass the Qwen model directory}
if [[ ! -f "$out/terminal/frozen.sha256" ]]; then
    sha256sum src/gsm8k_review/verification/{terminal,sensitivity}.py "$out/frozen.sha256" > "$out/terminal/frozen.sha256.tmp"
    mv "$out/terminal/frozen.sha256.tmp" "$out/terminal/frozen.sha256"
fi
for stage in dev holdout; do
    sha256sum -c "$out/terminal/frozen.sha256"
    "${INFERENCE_PYTHON:-python3}" -m gsm8k_review.verification.sensitivity collect "$stage" --model "$model_dir"
done
