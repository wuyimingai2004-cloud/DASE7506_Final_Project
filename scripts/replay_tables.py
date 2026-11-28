"""Rebuild the paper's main tables using released per-question records."""
import argparse
import csv
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsm8k_review.scoring import paired_counts


def groups(file, n):
    methods = defaultdict(dict)
    with (ROOT / "records" / file).open() as source:
        for row in csv.DictReader(source):
            method = methods[row["method"]]
            ident = row["item_id"]
            if ident in method:
                raise ValueError(f"Duplicate item {ident} in {file}")
            method[ident] = row
    ids = set(next(iter(methods.values())))
    if len(ids) != n or any(set(rows) != ids for rows in methods.values()):
        raise ValueError(f"Incomplete item pairing in {file}")
    return methods


def table_one():
    groups_sv = groups("verification/svamp.csv", 1000)
    methods = {"initial": "Initial", "ordinary": "Ordinary review", "old": "Gated prose review",
               "budget": "Low-budget review", "adaptive": "Disagreement 5-vote", "fixed": "Fixed 5-vote"}
    print("Table I. SVAMP (1,000 questions)")
    print("Strategy | Correct | Completions/item | Output tokens/item | Change from initial (pp)")
    baseline = sum(int(r["correct"]) for r in groups_sv["initial"].values())
    for key, name in methods.items():
        rows = groups_sv[key].values()
        correct = sum(int(r["correct"]) for r in rows)
        calls = sum(int(r["completions"]) for r in rows)
        tokens = sum(int(r["output_tokens"]) for r in rows)
        print(f"{name} | {correct} | {calls/len(rows):.2f} | {tokens/len(rows):.1f} | {100*(correct-baseline)/len(rows):+.2f}")
    cells = [0] * 4
    for ident, r in groups_sv["old"].items():
        old, new = int(r["correct"]), int(groups_sv["adaptive"][ident]["correct"])
        cells[(1-old)*2 + 1-new] += 1
    pair = paired_counts(*cells)
    print(f"Adaptive vs. gated: {pair['repaired']} fixes, {pair['broke']} regressions, "
          f"{pair['delta_pp']:+.2f} pp (95% CI {pair['lower_pp']:+.2f} to {pair['upper_pp']:+.2f}).")


def table_two():
    held = groups("distillation/held.csv", 384)
    sv = groups("distillation/svamp.csv", 1000)
    names = {"base":"Raw Qwen", "teacher":"Multi-answer teacher", "distilled":"Qwen self-distilled",
             "official":"Official solutions", "short":"Astra short", "detailed":"Astra detailed",
             "deepseek":"DeepSeek final"}
    with (ROOT / "records/distillation/teacher_audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    with (ROOT / "data/teaching/qwen.jsonl").open() as f:
        retained = sum(1 for line in f if line.strip())
    train = {"base":"—", "teacher":"—", "distilled":f"{retained}/{retained}", "official":f"{retained}/{retained}"}
    for key, field in [("short", "short_value"), ("detailed", "astra_value"), ("deepseek", "deepseek_value")]:
        num = sum(Fraction(r[field]) == Fraction(r["gold"]) for r in audit)
        train[key] = f"{num}/{len(audit)}"
    print("Table II. GSM8K held-out (384) and historical SVAMP (1,000), 512-token budget")
    print("Method | Correct train targets | GSM correct | Output tokens/item | SVAMP correct | Output tokens/item")
    for key, name in names.items():
        values = [name, train[key]]
        for rows in (held[key].values(), sv[key].values()):
            correct = sum(bool(r["prediction"]) and Fraction(r["prediction"]) == Fraction(r["gold"]) for r in rows)
            tokens = sum(int(r["output_tokens"]) for r in rows)
            values.extend([str(correct), f"{tokens/len(rows):.1f}"])
        print(" | ".join(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", choices=["1", "2", "all"], default="all")
    choice = parser.parse_args().table
    if choice in ("1", "all"):
        table_one()
    if choice in ("2", "all"):
        table_two()
