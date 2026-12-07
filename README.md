# When Is Extra Reasoning Worth Its Cost?

Wu Yiming, Wu Yuheng, and Wang Zheng · DASE7506 Advanced Machine Learning Methods · The University of Hong Kong

We compare two ways to improve Qwen2.5-3B-Instruct on math word problems: sampling extra answers when two solutions disagree, and distilling teacher solutions into a model that answers in one pass. [Read the paper (PDF)](paper.pdf)

- On SVAMP, disagreement-triggered voting reached 94.6% accuracy, compared with 94.5% for fixed five-answer voting, using 43% fewer output tokens.
- Self-distillation yielded 5 additional correct answers on the 384-question GSM8K holdout and 6 on the 1,000-question SVAMP set. Both paired 95% confidence intervals included zero.

## Reproduce the results

From the repository root, run this command with Python 3.10 or newer to rebuild Tables I and II from the included per-question records. It runs offline with the Python standard library.

```sh
python3 scripts/replay_tables.py
```

For a fresh GPU run, the [reproduction guide](docs/reproduction.md) gives the environment setup, pinned model and dataset downloads, and training and inference commands.

The [trained LoRA adapters](https://github.com/wuyimingai2004-cloud/DASE7506_Final_Project/releases/tag/lora-adapters-v1.0) are available by experiment, with checksums and a PEFT loading example.

## Repository layout

- [Verification and voting](src/gsm8k_review/verification) and [LoRA distillation](src/gsm8k_review/distillation)
- [Experiment configurations](configs) and [prompt templates](prompts)
- [Per-question scores, timing and training records](records) and [paper figures](figures)
