#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
out=experiments/solver_distillation
analysis_python=${ANALYSIS_PYTHON:-python3}
infer_python=${INFER_PYTHON:-python3}
module=gsm8k_review.distillation
mkdir -p "$out/logs"
exec 9>"$out/.campaign.lock"
flock -n 9 || exit 1
"$analysis_python" -m "$module.study" prepare
if [[ ! -f "$out/frozen.sha256" ]]; then
    sha256sum "$out"/{manifests,refs}/*.jsonl "$out/protocol.json" src/gsm8k_review/distillation/{study,train,generate}.py > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
# An already running teacher generation may finish while this script is queued.
exec 8>"$out/.base.lock"
flock 8
if ! "$analysis_python" -m "$module.verify" base; then
    "$infer_python" -u -m "$module.generate" base
    "$analysis_python" -m "$module.verify" base
fi
flock -u 8
"$analysis_python" -m "$module.study" select
for arm in distilled official; do
    "$analysis_python" -u -m "$module.train" "$arm"
    if ! "$analysis_python" -m "$module.verify" "$arm"; then
        "$infer_python" -u -m "$module.generate" "$arm"
        "$analysis_python" -m "$module.verify" "$arm"
    fi
done
"$analysis_python" -m "$module.score" queue
