#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export R1_TRAIN_CONTEXT=${R1_TRAIN_CONTEXT:-1536}
out=experiments/r1_distillation
case "$R1_TRAIN_CONTEXT" in
    1536) ;;
    3072) out="${out}_3072" ;;
    *) echo "Supported training contexts are 1536 and 3072" >&2; exit 2 ;;
esac
export PYTHONPATH=${R1_CODE_ROOT:-src}
analysis_python=${ANALYSIS_PYTHON:-python3}
infer_python=${INFER_PYTHON:-python3}
module=gsm8k_review.distillation
mkdir -p "$out"
exec 9>"$out/.campaign.lock"
flock -n 9 || exit 1
python3 -m "$module.r1_source"
"$analysis_python" -m "$module.r1_study"
if [[ ! -e "$out/frozen.sha256" ]]; then
    sha256sum "$out"/{protocol.json,targets.jsonl,selection.jsonl} "$PYTHONPATH"/gsm8k_review/distillation/r1_{source,study,train}.py > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
if [[ ! -e "$out/inference.sha256" ]]; then
    sha256sum "$PYTHONPATH"/gsm8k_review/distillation/r1_{generate,score}.py > "$out/inference.sha256.tmp"
    mv "$out/inference.sha256.tmp" "$out/inference.sha256"
fi
sha256sum --quiet -c "$out/inference.sha256"
for arm in final_only with_reasoning; do
    "$analysis_python" -u -m "$module.r1_train" "$arm"
done
for arm in final_only with_reasoning; do
    "$infer_python" -u -m "$module.r1_generate" "$arm"
done
python3 -m "$module.r1_score" queue
