#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=experiments/astra_length_matched
export PYTHONPATH=${ASTRA_CODE_ROOT:-src} R1_TRAIN_CONTEXT=3072 OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
train_python=${ANALYSIS_PYTHON:-python3}
infer_python=${INFER_PYTHON:-python3}
teacher=gsm8k_review.distillation.astra_detailed_teacher
student=gsm8k_review.distillation.astra_length_study
mkdir -p "$out"

case "$1" in
teacher)
    exec 8>"$out/.teacher.lock"
    flock -n 8
    for step in prepare pilot collect revision_list revise targets; do
        "$train_python" -u -m "$teacher" "$step"
    done
    ;;
students)
    exec 9>"$out/.students.lock"
    flock -n 9
    python3 -u -m "$student" controls
    for pair in 'all480 deepseek' 'all480 short' 'matched467 short' 'all480 detailed' 'matched467 detailed'; do
        read -r cohort arm <<< "$pair"
        if [[ "$arm" == detailed ]]; then
            while [[ ! -s "$out/teacher_audit.jsonl" ]]; do
                if grep -q Traceback "$out/teacher.log"; then echo "Teacher process needs attention"; exit 1; fi
                sleep 8
            done
        fi
        "$train_python" -u -m "$student" train "$cohort" "$arm"
        "$infer_python" -u -m "$student" generate "$cohort" "$arm"
    done
    for cohort in all480 matched467; do python3 -u -m "$student" queue "$cohort"; done
    ;;
*) echo 'Use teacher or students.' >&2; exit 2 ;;
esac
