"""Paired compute/accuracy accounting on saved generations from either study."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from gsm8k_review.analyze import json_lines, write_csv
from gsm8k_review.verification.adaptive_vote import SAMPLES, route
from gsm8k_review.verification.consensus import num, read, save
from gsm8k_review.verification.review_budget import plans
from gsm8k_review.verification.worksheet_score import compare


def analyze(folder, dataset, out):
    gsm = dataset == "gsm8k"
    rundir = folder / ("runs/test" if gsm else "runs")
    scorefile = folder / ("analysis/test/item_scores.csv" if gsm else "analysis/items.csv")
    scored = {r["item_id"]:r for r in csv.DictReader(scorefile.open())}
    items = {}
    for i,row in scored.items():
        def saved(c):
            return read(rundir/f"{i}.{c}.json")
        b,r,s = saved("B"),saved("R"),saved("S")
        replies={"B":b["reply"],"R":r["reply"],**{k:v["reply"] for k,v in zip(SAMPLES,s["samples"])}}
        values={k:num(v) for k,v in replies.items()}
        policy=route(replies)
        # Non-readable winners are possible only for the original reply or the vote's first-sample tie fallback.
        outputs={"B":b["output_tokens"],"R":r["output_tokens"],
                 **{k:v["output_tokens"] for k,v in zip(SAMPLES,s["samples"])}}
        items[i]=dict(values=values,adaptive=policy["adaptive"],policies=policy,readable=values["B"] is not None,
                      initial_tokens=b["output_tokens"],outputs=outputs)
    totals, rows = {}, []
    for i,extra in plans(items):
        x,row=items[i],scored[i]
        methods={k:x["policies"][k] for k in ("initial","adaptive","sample_vote","fixed")}
        assert extra["early_three"][0]==methods["sample_vote"][0]
        assert extra["early_five"][0]==methods["fixed"][0]
        methods.update(extra)
        entry={"item_id":i,"gold":row["gold"]}
        for k,(src,calls) in methods.items():
            if src=="B":
                correct=int(row["B" if gsm else "initial"])
            elif src==x["policies"]["sample_vote"][0] and x["values"][src] is None:
                correct=int(row["vote" if gsm else "sample_vote"])
            else:
                assert x["values"][src] is not None
                correct=int(Fraction(x["values"][src])==Fraction(row["gold"]))
            entry[k]=correct
            entry[k+"_source"]=src
            entry[k+"_calls"]=len(calls)
            entry[k+"_tokens"]=sum(x["outputs"][c] for c in calls)
            total=totals.setdefault(k,Counter())
            total.update(correct=correct,completions=len(calls),output_tokens=entry[k+"_tokens"],reviewed=int(len(calls)>1))
        rows.append(entry)
    for k in ("random_budget","budget"):
        assert totals[k]["completions"] <= len(rows)+len(rows)//2
    pairs=[("initial","budget"),("initial","random_budget"),("random_budget","budget"),("adaptive","budget"),
           ("initial","adaptive"),("fixed","adaptive"),("sample_vote","early_three"),("fixed","early_five")]
    summary=dict(n=len(rows), totals=totals, paired={a+"->"+b:compare(rows,a,b) for a,b in pairs})
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/(dataset+"_budget_items.csv"),rows)
    save(out/(dataset+"_budget.json"),summary)
    for k,v in totals.items(): print(dataset,k,dict(v))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset",choices=["gsm8k","svamp"])
    ap.add_argument("folder",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    analyze(args.folder,args.dataset,args.output)
