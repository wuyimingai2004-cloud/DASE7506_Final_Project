"""Audit paired microbenchmark blocks and count batch-order effects separately."""
from collections import Counter
from statistics import median
from gsm8k_review.verification.adaptive_external import ROOT
from gsm8k_review.verification.consensus import read, save


def summarize():
    path=ROOT/"timing"
    design=read(path/"design.json")
    all_ids=[]
    totals={"fixed":Counter(),"early":Counter()}
    same_text=same_numeric=missing_value=common=identical_common=0
    block_differences=[]
    for j in range(8):
        block=read(path/f"block-{j}.json")
        all_ids.extend(block["ids"])
        for label in totals:
            one=block[label]
            totals[label]["seconds"]+=one["seconds"]
            for answers in one["rows"].values():
                totals[label]["output_tokens"]+=sum(x["output_tokens"] for x in answers.values())
                totals[label]["completions"]+=len(answers)
        block_differences.append(block["early"]["seconds"]-block["fixed"]["seconds"])
        for ident in block["ids"]:
            fixed,early=block["fixed"],block["early"]
            a=fixed["rows"][ident][fixed["chosen"][ident]]
            b=early["rows"][ident][early["chosen"][ident]]
            same_text+=a["sha"]==b["sha"]
            if a["value"] is None or b["value"] is None:
                missing_value+=1
            else:
                from decimal import Decimal
                same_numeric+=Decimal(a["value"])==Decimal(b["value"])
            for key,v in early["rows"][ident].items():
                common+=1
                identical_common+=v["sha"]==fixed["rows"][ident][key]["sha"]
    assert all_ids==design["item_ids"] and len(set(all_ids))==96
    result=dict(n=len(all_ids),totals=totals,same_selected_reply=same_text,
                same_readable_value=same_numeric,unreadable_pair=missing_value,
                identical_common_replies=identical_common,common_replies=common,
                block_seconds_early_minus_fixed=block_differences,median_block_difference=median(block_differences))
    save(path/"summary.json",result)
    print(result)


if __name__=="__main__":
    summarize()
