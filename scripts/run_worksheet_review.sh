#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?usage: run_worksheet_review.sh dev or test}
case "$stage" in dev|test) ;; *) exit 2 ;; esac
export PYTHONPATH=src HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
out=experiments/worksheet_review
mkdir -p "$out/logs"
exec 9>"$out/logs/$stage.lock"
flock -n 9 || exit 1
prep=${PREP_PYTHON:-python3}
runtime=${INFERENCE_PYTHON:-python3}
if [[ "$stage" == dev ]]; then
    "$prep" -m gsm8k_review.verification.worksheet_study prepare
else
    test -s "$out/frozen.sha256"
    sha256sum -c "$out/frozen.sha256"
fi
"$runtime" -u -m gsm8k_review.verification.worksheet_study run "$stage"
