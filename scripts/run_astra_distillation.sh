#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
out=experiments/astra_distillation
train_python=${ANALYSIS_PYTHON:-python3}
infer_python=${INFER_PYTHON:-python3}
mod=gsm8k_review.distillation
mkdir -p "$out"
exec 9>"$out/.campaign.lock"
flock -n 9 || exit 1
python3 -m "$mod.astra_teacher" prepare
if [[ ! -e "$out/frozen.sha256" ]]; then
    sha256sum "$out"/questions/*.jsonl "$out/protocol.json" src/gsm8k_review/distillation/{astra_teacher,astra_study,train,generate}.py > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
python3 -u -m "$mod.astra_teacher" pilot
python3 -u -m "$mod.astra_teacher" collect
python3 -m "$mod.astra_study" teacher
python3 -m "$mod.astra_study" select
for arm in astra matched_qwen; do
    if [[ "$arm" == matched_qwen && -n "${OFFLOAD_MATCHED_ACTIVATIONS:-}" ]] && \
        python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["retained"] == 483)' "$out/selection.json"; then
        project_src="$PWD/src"
        (cd "$out/students/$arm" && PYTHONPATH="$project_src" "$train_python" -u -m "$mod.activation_offload")
    else
        "$train_python" -u -m "$mod.astra_study" fit "$arm"
    fi
    "$infer_python" -u -m "$mod.astra_study" predict "$arm"
done
python3 -m "$mod.astra_study" queue
