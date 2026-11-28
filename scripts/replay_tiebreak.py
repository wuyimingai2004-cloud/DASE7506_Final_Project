"""Replay one blind tie-breaking vote without regenerating or changing original answers."""
import argparse
import csv
import io
import json
import tarfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from gsm8k_review.scoring import paired_counts
from gsm8k_review.verification.adaptive_vote import FIVE, SAMPLES, route, winner
from gsm8k_review.verification.consensus import decide, num


def replay(records, rows, initial_score):
    stats = {name:Counter() for name in ("broad","deadlock")}
    for r in rows:
        ident = r["item_id"]
        answers = records[ident]
        replies = {k:answers[k]["reply"] for k in ("B","R")}
        replies.update({k:s["reply"] for k,s in zip(SAMPLES,answers["S"]["samples"])})
        original, _ = route(replies)["adaptive"]
        values = {k:num(text) for k,text in replies.items()}
        def correct(key):
            if key == "B":
                return int(r[initial_score])
            return int(values[key] is not None and Fraction(values[key]) == Fraction(r["gold"]))
        before = correct(original)
        top = Counter(v for v in values.values() if v is not None).most_common(2)
        disputed = decide(replies["B"],replies["R"])[0] is None
        broad = not top or top[0][1] < 3
        deadlock = not top or top[0][1] < 2 or (len(top) > 1 and top[0][1] == top[1][1])
        for name,trigger,fallback in (("broad",broad,"B"),("deadlock",deadlock,original)):
            src = original
            totals = stats[name]
            if disputed and trigger:
                extra = answers["V"]
                # Use only a question-only independent verification, as saved by the earlier protocol.
                assert len(extra["messages"]) == 2 and extra["messages"][0]["role"] == "system"
                assert extra["messages"][1]["role"] == "user" and extra["item_id"] == ident
                values["V"] = num(extra["reply"])
                src = winner(values,FIVE+("V",),2,fallback)
                totals["extra_completions"] += 1
                totals["extra_output_tokens"] += extra["output_tokens"]
            after = correct(src)
            totals.update(n=1,before=before,after=after,repairs=int(after>before),damage=int(after<before))
    for result in stats.values():
        a=result["before"]-result["damage"]
        both_wrong = result["n"] - a - result["damage"] - result["repairs"]
        pair = paired_counts(a, result["damage"], result["repairs"], both_wrong)
        result["interval_pp"] = [pair["lower_pp"], pair["upper_pp"]]
    return stats


def from_archive(path, gsm):
    prefix = "experiments/worksheet_review/" if gsm else "experiments/adaptive_review/"
    run = prefix + ("runs/test/" if gsm else "runs/")
    scores = prefix + ("analysis/test/item_scores.csv" if gsm else "analysis/items.csv")
    records, rows = {}, []
    def collect(name, data):
        if name == scores:
            rows.extend(csv.DictReader(io.StringIO(data().decode())))
        elif name.startswith(run) and name.endswith((".B.json",".R.json",".S.json",".V.json")):
            row=json.loads(data())
            records.setdefault(row["item_id"],{})[row["condition"]]=row
    if gsm:
        with ZipFile(path) as ar:
            for name in ar.namelist():
                collect(name,lambda:ar.read(name))
    else:
        with tarfile.open(path,"r|gz") as ar:
            for member in ar:
                if member.isfile():
                    collect(member.name.removeprefix("./"),lambda:ar.extractfile(member).read())
    assert len(rows)==len({r["item_id"] for r in rows})==(719 if gsm else 1000)
    return replay(records,rows,"B" if gsm else "initial")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,help="Folder containing the two archived experiments")
    folder=parser.parse_args().results
    for label,archive in [("gsm8k","GSM8K-worksheet-review.zip"),("svamp","SVAMP-adaptive-review.tar.gz")]:
        print(label,json.dumps(from_archive(folder/archive,label=="gsm8k"),indent=2))
