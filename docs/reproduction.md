# Reproducing the experiments

Run the examples from the repository root in Bash on a Linux NVIDIA GPU host. A paper-table replay needs only Python and the checked-in records:

```bash
python3 scripts/replay_tables.py
```

## Runtime and source data

Use separate virtual environments for vLLM inference and LoRA training. The original inference environment used vLLM 0.11.2, PyTorch 2.9.0 and Transformers 4.57.6. Training records report PyTorch 2.11.0+cu130, Transformers 5.10.4 and PEFT 0.18.1. Select PyTorch wheels compatible with the host's driver for each environment. The historical warm timings were taken on a shared RTX 4090. The shell runners use GNU sha256sum, curl and flock.

```bash
python3.11 -m venv .venv-infer
python3.11 -m venv .venv-train
.venv-infer/bin/pip install -r requirements/inference.txt
.venv-train/bin/pip install -r requirements/training.txt
export PYTHONPATH="$PWD/src"
export QWEN_MODEL_DIR="$PWD/models/Qwen2.5-3B-Instruct"
export INFER_PYTHON="$PWD/.venv-infer/bin/python"
export ANALYSIS_PYTHON="$PWD/.venv-train/bin/python"
export INFERENCE_PYTHON="$INFER_PYTHON"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
python3 -m gsm8k_review.download --model "$QWEN_MODEL_DIR"
mkdir -p experiments/adaptive_review/source
curl --fail --location --retry 3 \
  https://raw.githubusercontent.com/arkilpatel/SVAMP/78e727689e1c1bebfc4be39c446898e8e10b0518/SVAMP.json \
  -o experiments/adaptive_review/source/SVAMP.json
python3 -m gsm8k_review.distillation.r1_source
"$ANALYSIS_PYTHON" scripts/prepare_paper_inputs.py all
```

The model and GSM8K downloader checks the file digests against the pinned Hugging Face revisions. The input builder verifies SVAMP's SHA-256, regenerates English question manifests and official references from the original GSM8K rows, joins the public R1 records by question, and checks five full training files against their archived SHA-256 digests. The committed project teacher outputs contain the selected Qwen and Astra solutions by question ID. No Astra API or session is needed for these steps. For the routing experiment alone use `verification` in place of `all` and skip the R1 download. For Qwen self-distillation or the official-solution control, use `qwen` and skip the R1 download.

| Original release | Revision |
|---|---|
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` |
| [SVAMP](https://github.com/arkilpatel/SVAMP) | `78e727689e1c1bebfc4be39c446898e8e10b0518` |
| [PaddlePaddle GSM8K_distilled_zh](https://huggingface.co/datasets/PaddlePaddle/GSM8K_distilled_zh) | `6a5ae456f5bd7f739f6cf07b9f0f4add64d5d306`, English question and teacher-response fields |

## Routing and warm timing

```bash
bash scripts/run_adaptive_external.sh
# Resolve the masked format queue before invoking the scorer.
python3 -m gsm8k_review.verification.adaptive_score score
python3 scripts/analyze_review_budget.py svamp experiments/adaptive_review experiments/adaptive_review/budget
"$INFER_PYTHON" scripts/benchmark_vote_stopping.py
"$INFER_PYTHON" scripts/benchmark_capped_review.py
```

The generation script collects the common answers, including the extra samples needed by the fixed-vote control, then writes an anonymized numeric-format queue. Supply `experiments/adaptive_review/analysis/format_decisions.jsonl`, with one JSON object per queue key containing `key` and a numerical string or null in `value`. Read the unresolved response without its method or reference label. The scorer computes numerical correctness, fixes, regressions, per-policy logical costs and paired intervals. `records/verification/svamp.csv` contains the scored per-item observations for all ten prespecified strategies. The warm timing scripts use batches with different schedules.

## Single-pass students

After preparing the inputs, the following commands refit the two 483-example Qwen and official-solution students and generate held-out predictions:

```bash
for arm in distilled official; do
  "$ANALYSIS_PYTHON" -m gsm8k_review.distillation.train "$arm"
  "$INFER_PYTHON" -m gsm8k_review.distillation.generate "$arm"
done
```

To rescore this comparison from fresh generations, run the routing experiment above and `"$INFER_PYTHON" -m gsm8k_review.distillation.generate base` to collect the fresh raw solver and teacher answers. Run `python3 -m gsm8k_review.distillation.score queue`, resolve each stage's `analysis/{held,svamp}/format_queue.jsonl` into a sibling `decisions.jsonl` with the same keys and numeric values or null, then run `python3 -m gsm8k_review.distillation.score score`. The module also records the teacher generation cost. Historical blinded readings for the original replies are provided under `records/transcriptions/`. Reuse a reading only for its exact matching hash.

For the public R1 trace ablation, these commands use the reconstructed training targets directly:

```bash
for context in 1536 3072; do
  for arm in final_only with_reasoning; do
    R1_TRAIN_CONTEXT=$context "$ANALYSIS_PYTHON" -m gsm8k_review.distillation.r1_train "$arm"
    R1_TRAIN_CONTEXT=$context "$INFER_PYTHON" -m gsm8k_review.distillation.r1_generate "$arm"
  done
done
```

For the matched external teachers, the 480-question fits can be run one at a time:

```bash
for arm in short detailed deepseek; do
  R1_TRAIN_CONTEXT=3072 "$ANALYSIS_PYTHON" -m gsm8k_review.distillation.astra_length_study train all480 "$arm"
  R1_TRAIN_CONTEXT=3072 "$INFER_PYTHON" -m gsm8k_review.distillation.astra_length_study generate all480 "$arm"
done
```

For scoring new R1 or matched-teacher outputs, the scorers join the original raw-Qwen and self-distilled comparator scores. Run `"$ANALYSIS_PYTHON" scripts/prepare_paper_inputs.py all --restore-comparators` in a fresh workspace to install those frozen comparator gradebooks, or produce the comparator scores in the previous steps. The input builder refuses to overwrite a differing file. Then use the matching scorer with `queue`, resolve the anonymized keys to `decisions.jsonl`, and invoke `score`:

```bash
R1_TRAIN_CONTEXT=3072 python3 -m gsm8k_review.distillation.r1_score queue
# Resolve queues for the 467-item arm in experiments/r1_distillation_3072/analysis/.
R1_TRAIN_CONTEXT=3072 python3 -m gsm8k_review.distillation.r1_score score
R1_TRAIN_CONTEXT=3072 python3 -m gsm8k_review.distillation.astra_length_study queue all480
# Resolve queues in experiments/astra_length_matched/all480/analysis/.
R1_TRAIN_CONTEXT=3072 python3 -m gsm8k_review.distillation.astra_length_study score all480
```

Use context 1536 for the 375-item R1 cohort. These contexts limit the **training** sequence; both cohorts generate up to 1,536 **output** tokens and evaluate the same generation's 512-token prefix. The matched 467-example DeepSeek arm reuses the corresponding R1 final-only fit. Source prompts for the optional Astra teacher acquisition are in `astra_teacher.py` and `astra_detailed_teacher.py`. The archived study used model identifier `gpt-6.2-astra` with medium effort. Historical teacher-session auditing is optional and takes a user-supplied `ASTRA_SESSION_DIR`.

## Supporting evidence

The `records/appendix` files contain the original study-specific score sheets and aggregates for the early GSM8K experiments, worksheet control, R1 ablations and first-difference referee. Earlier experiments used sequentially disjoint development sets. Later appendix replays based on previously scored questions have a different evidentiary status from the frozen primary SVAMP comparison. The `records/training` files give fit time and supervised tokens per trained arm; these are separate measurements.
