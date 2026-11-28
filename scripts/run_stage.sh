#!/usr/bin/env bash
# Run from the server's experiment directory.
set -euo pipefail
stage=${1:?Use pilot or test}
model_dir=${2:?Pass the local Qwen model directory}
inference_python=${INFERENCE_PYTHON:-python3}
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
if [[ "$stage" == pilot ]]; then
    if [[ ! -f logs/pilot-resume.sha256 ]]; then
        "$inference_python" -m gsm8k_review.run pilot --model "$model_dir" --pause-after-b
        sha256sum runs/pilot/*.B.json > logs/pilot-resume.sha256
    fi
elif [[ "$stage" == test ]]; then
    python3 -c 'import json; s=json.load(open("analysis/pilot/summary.json")); assert (s["raw_replies"],s["checked_parent_links"]) == (60,20)'
else
    exit 2
fi
"$inference_python" -m gsm8k_review.run "$stage" --model "$model_dir"
if [[ "$stage" == pilot ]]; then sha256sum --check logs/pilot-resume.sha256; fi
python3 -m gsm8k_review.analyze "$stage"
