"""Replay candidate decisions using the archived worksheet experiment."""
import argparse
import csv
import io
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from gsm8k_review.verification.adaptive_vote import SAMPLES, route
from gsm8k_review.verification.consensus import num, save
from gsm8k_review.verification.worksheet_score import compare


def replay(archive, stage):
    prefix = "experiments/worksheet_review/"
    scores = csv.DictReader(io.StringIO(archive.read(prefix + f"analysis/{stage}/item_scores.csv").decode()))
    rows, demand, tokens = [], Counter(), Counter()
    early = 0
    for item in scores:
        base = prefix + f"runs/{stage}/{item['item_id']}."
        def get(label):
            return json.loads(archive.read(base + label + ".json"))
        saved = {k:get(k) for k in ("B","R","C","S")}
        samples = saved["S"]["samples"]
        replies = {k:saved[k]["reply"] for k in ("B", "R")}
        replies.update({k:v["reply"] for k,v in zip(SAMPLES, samples)})
        row = {"old": int(item["old"]), "ordinary": int(item["C"])}
        old_calls = ["B","R"]
        if item["old_reason"] in ("third_not_supporting","corroborated"):
            saved["V"] = get("V")
            old_calls.append("V")
        for control, labels in [("old",old_calls),("ordinary",("B","C"))]:
            demand[control] += len(labels)
            tokens[control] += sum(saved[k]["output_tokens"] for k in labels)
        strategies = route(replies)
        for strategy, (src, calls) in strategies.items():
            demand[strategy] += len(calls)
            tokens[strategy] += sum(samples[int(k[1])-1]["output_tokens"] if k in SAMPLES
                                    else saved[k]["output_tokens"] for k in calls)
            if strategy == "sample_vote":
                assert src == SAMPLES[int(item["vote_sample"])]
                row[strategy] = int(item["vote"])
            elif src in ("B", "R"):
                row[strategy] = int(item[src])
            else:
                value = num(replies[src])
                assert value is not None
                row[strategy] = int(Fraction(value) == Fraction(item["gold"]))
        early += len(strategies["adaptive"][1]) == 2
        rows.append(row)
    return dict(n=len(rows), early=early, scores={k:sum(r[k] for r in rows) for k in rows[0]},
                calls=dict(demand), output_tokens=dict(tokens),
                pairs={k:compare(rows, "old", k) for k in demand},
                versus_initial={k:compare(rows, "initial", k) for k in demand})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        result = {stage:replay(archive, stage) for stage in ("dev", "test")}
    save(args.output, result)
    for stage, row in result.items():
        print(stage, row["n"], row["early"], row["scores"], row["calls"])
