# When Is Extra Reasoning Worth Its Cost?

DASE7506 Advanced Machine Learning Methods, The University of Hong Kong. Wu Yiming and Wu Yuheng.

We study when to spend additional computation on a fixed Qwen2.5-3B-Instruct math solver. At test time, the solver compares an initial answer with an independent re-solve and draws three additional samples on disagreement. At training time, a rank-16 LoRA student learns from Qwen, official GSM8K solutions, Astra, or public DeepSeek-R1 demonstrations and then answers in one greedy pass.

## Reproduce the two main tables

From the repository root, with Python 3.10 or newer:

```sh
python3 scripts/replay_tables.py 1
python3 scripts/replay_tables.py 2
```

Both commands run offline using the Python standard library. Table I sums correctness, consumed completions and generated tokens per question and recalculates the paired confidence interval. Table II compares each recorded numerical prediction with its gold value and aggregates generated tokens at the 512-token budget. It also reports teacher-target accuracy on the selected training cohorts. Running the script without an argument prints both tables.

| Paper result | Frozen observation |
|---|---|
| SVAMP, 1,000 items | Greedy 915, gated prose review 936, low-budget review 938, disagreement-triggered voting 946, fixed voting 945. Adaptive voting fixed 13 and broke 3 relative to gated prose review. It used 358.2 output tokens/item versus 628.2 for fixed voting. |
| Single-pass LoRA | Against raw Qwen, self-distillation gained 5 correct GSM8K answers and 6 SVAMP answers. Both paired confidence intervals include zero. On the same 480 training questions, the DeepSeek final and Astra detailed students scored 357 and 240 respectively on the 384-item GSM8K holdout. |
| Reasoning supervision | In the 467-item cohort, final-only vs. reasoning-plus-final scored 925 vs. 898 on SVAMP at 512 output tokens and 925 vs. 911 at 1,536. Supervised tokens increased from 195,380 to 1,072,174. |

The 384-question GSM8K holdout comes from the official **training** split, after excluding earlier project questions. SVAMP was an external evaluation of the frozen adaptive voting policy and was subsequently reused for the student comparisons. The 947/1,000 tie-break result is a later exploratory replay.

## Find the implementation and evidence

| Paper component | Files |
|---|---|
| Fig. 1, prompts and routing | [System overview](figures/system-overview.pdf), [prompt files](prompts), [frozen protocols including B/C/R/V and the worksheet prompt](configs), [routing and scoring implementation](src/gsm8k_review/verification) |
| Table I and Fig. 2 | [Per-item policy decisions and logical costs](records/verification/svamp.csv), [individual warm GPU timings](records/verification/timing.csv), [published figure](figures/accuracy-and-inference-cost.pdf) |
| Table II and Fig. 3 | [Paired numerical predictions, teacher audit, and generation diagnostics](records/distillation), [training and student scoring code](src/gsm8k_review/distillation), [published figure](figures/distillation-comparison.pdf) |
| Fig. 4 and Table VII | Per-item [375-example](records/appendix/r1_distillation) and [467-example](records/appendix/r1_distillation_3072) results, [training measurements](records/training), [published figure](figures/r1-budget-ablation.pdf) |
| Earlier GSM8K rounds, first-difference referee, and timing controls | [Appendix records](records/appendix) and [experiment entry points](scripts) |

[GPU setup, data preparation, training and inference commands](docs/reproduction.md) include the pinned dataset revisions and SHA-256 verification. The public R1 trace corpus and base weights are fetched from their original releases. The selected project-generated Qwen and Astra demonstrations are bundled so that rebuilding the training targets requires no new paid teacher calls.

To render Figures 2–4 from the paper's plotting specification, install `requirements/figures.txt` and run `python3 scripts/generate_figures.py`. The plotted values are the publication snapshot. The replay commands above independently calculate the main figures' table values. The editable [Figure 1 SVG](figures/system-overview.svg) embeds Inter under the [SIL Open Font License](figures/Inter-LICENSE.txt). To export Figure 1 as well, set `CHROME_BIN` to a Chromium executable and pass `--overview`.

## Record definitions

`item_id` is the join key. An empty final numerical prediction counts as incorrect. `output_tokens` is the sum over the completions a strategy consumes, including rejected candidates. The timing file distinguishes two passes of 96 items from eight blocks of 12. Compare methods within the same schedule. The archived training records also report fit time, number of steps, supervised tokens, and GPU memory.

The code supports fresh GPU generation and fitting. The published single-seed observations, blinded formatting decisions and shared-device wall times describe the original runs. Fresh generation or training can yield different responses, timings and scores.
