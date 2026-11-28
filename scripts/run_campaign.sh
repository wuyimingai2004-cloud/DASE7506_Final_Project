#!/usr/bin/env bash
# Run on the server under nohup and setsid; the lock permits one writer.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 9>logs/campaign.lock
flock -n 9 || exit 1
export PYTHONPATH=src
export INFERENCE_PYTHON=${INFERENCE_PYTHON:-python3}
model_dir=${1:?Pass the local Qwen model directory}
status() {
    date -u "+%FT%TZ $1" > logs/campaign.status.tmp
    mv logs/campaign.status.tmp logs/campaign.status
    cat logs/campaign.status
}
trap 'status "failed at line $LINENO (exit $?)"' ERR
printf '%s\n' "$$" > logs/campaign.pid
status "downloading"
python3 -u -m gsm8k_review.download --model "$model_dir"
python3 -m gsm8k_review.prepare
sha256sum src/gsm8k_review/{analyze,scoring,run}.py config/protocol.json prompts/*.txt > logs/frozen.sha256
for stage in pilot test; do
    status "running $stage"
    sha256sum -c logs/frozen.sha256 >/dev/null
    for attempt in 1 2 3; do
        log="logs/$stage-$(date -u +%Y%m%dT%H%M%SZ)-attempt-$attempt.log"
        if bash scripts/run_stage.sh "$stage" "$model_dir" > "$log" 2>&1; then
            break
        fi
        if [[ $attempt == 3 ]] || ! grep -Eiq 'out of memory|free memory on device|No available memory|memory profiling|GPU memory allocation' "$log"; then
            status "failed in $stage; see $log"
            exit 1
        fi
        sleep 60
    done
done
status "completed pilot and test"
