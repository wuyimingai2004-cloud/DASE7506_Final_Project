#!/usr/bin/env bash
# From the server experiment root; reuses the original pinned model and dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
out=experiments/evidence_review
mkdir -p "$out/logs"
exec 9>"$out/logs/campaign.lock"
flock -n 9 || exit 1
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
model_dir=${1:?Pass the Qwen2.5-3B-Instruct directory}
prep_python=${PREP_PYTHON:-python3}
infer_python=${INFERENCE_PYTHON:-python3}
trap 'echo "failed at line $LINENO" > "$out/logs/status"' ERR
"$prep_python" -m gsm8k_review.verification.sample
if [[ ! -f "$out/frozen.sha256" ]]; then
    sha256sum src/gsm8k_review/verification/*.py src/gsm8k_review/scoring.py "$out"/{protocol.json,manifests/*.jsonl,prompts/*.txt} > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
for stage in dev holdout; do
    echo "running $stage" > "$out/logs/status"
    sha256sum -c "$out/frozen.sha256" > "$out/logs/$stage-freeze.log"
    "$infer_python" -u -m gsm8k_review.verification.run "$stage" --model "$model_dir" >> "$out/logs/$stage.log" 2>&1
    python3 -m gsm8k_review.verification.evaluate "$stage" > "$out/logs/$stage-scores.json"
done
echo "inference and strict scoring complete" > "$out/logs/status"
