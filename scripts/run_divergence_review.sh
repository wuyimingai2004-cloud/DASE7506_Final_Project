#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
out=experiments/divergence_review
mkdir -p "$out"
exec 9>"$out/.campaign.lock"
flock -n 9 || exit 1
python3 -m gsm8k_review.verification.divergence_study prepare
if [[ ! -e "$out/frozen.sha256" ]]; then
    test ! -d "$out/baseline"
    sha256sum "$out"/protocol.json "$out"/manifests/*.jsonl "$out"/scoring/fresh.jsonl \
      src/gsm8k_review/verification/{adaptive_vote,consensus,first_difference,divergence_study,divergence_score,worksheet_score,terminal,policy}.py \
      src/gsm8k_review/{scoring,analyze}.py scripts/run_divergence_review.sh > "$out/frozen.sha256.tmp"
    mv "$out/frozen.sha256.tmp" "$out/frozen.sha256"
fi
sha256sum --quiet -c "$out/frozen.sha256"
"${INFER_PYTHON:-python3}" -u -m gsm8k_review.verification.divergence_study run
for stage in svamp gsm_test fresh; do
    python3 -m gsm8k_review.verification.divergence_score queue "$stage"
    if [[ "$stage" != fresh ]] || [[ ! -s "$out/analysis/fresh/format_queue.jsonl" ]]; then
        python3 -m gsm8k_review.verification.divergence_score score "$stage"
    fi
done
