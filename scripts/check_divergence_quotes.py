"""Sensitivity of the recorded decisions to requiring a verbatim quotation."""
import csv
import re
from collections import Counter

from gsm8k_review.verification.consensus import read
from gsm8k_review.verification.divergence_study import ROOT, STAGES
from gsm8k_review.verification.first_difference import verdict


def main():
    for stage in STAGES:
        stats=Counter()
        with (ROOT/f"analysis/{stage}/items.csv").open() as file:
            for row in csv.DictReader(file):
                before=int(row["baseline"])
                after=int(row["full"])
                if row["reason"]=="unmatched_quote":
                    ident=row["item_id"]
                    base=read(ROOT/f"baseline/{stage}/{ident}.json")
                    audit=read(ROOT/f"referee/{stage}/{ident}.J.json")
                    # Bypass just the substring gate; retain the other original validation checks.
                    text,n=re.subn(r"(?is)(\n\s*Quote:\s*).*?(\s*\n\s*Check:)",
                                   lambda m:m[1]+base["question"]+m[2],audit["reply"],count=1)
                    assert n==1
                    chosen,_=verdict(base["question"],base["pair"],text)
                    if chosen!=row["incumbent_source"]:
                        assert chosen==row["rival_source"]
                        after=int(row["rival_correct"])
                        stats["additional_switches"]+=1
                stats.update(n=1,correct=after,repaired=int(after>before),broke=int(after<before))
        print(stage,dict(stats))


if __name__=="__main__":
    main()
