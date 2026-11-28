"""Replay the referee protocol and charge every invoked answer, including abstentions."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction

from ..analyze import json_lines, write_csv
from .adaptive_external import encode_lines
from .consensus import read, save, num
from .divergence_study import ROOT, SV, WS, STAGES
from .first_difference import messages, prepare_pair, verdict
from .worksheet_score import compare, explicit_value


def reference(stage):
    if stage=="fresh":
        return {r["item_id"]:(Fraction(r["gold"]),None) for r in json_lines(ROOT/"scoring/fresh.jsonl")}
    if stage=="svamp":
        path=SV/"analysis/items.csv";col="initial"
    else:
        path=WS/"analysis/test/item_scores.csv";col="B"
    with path.open() as fh:
        return {r["item_id"]:(Fraction(r["gold"]),int(r[col])) for r in csv.DictReader(fh)}


def evaluate(stage,action):
    folder=ROOT/"analysis"/stage
    folder.mkdir(parents=True,exist_ok=True)
    refs=reference(stage) if action=="score" else {}
    choices=folder/"format_decisions.jsonl"
    manual={x["key"]:x["value"] for x in json_lines(choices)} if choices.exists() else {}
    rowset=[];queue={};totals={s:Counter() for s in ("baseline","full","close")}
    reasons=Counter();transitions=Counter()
    for item in json_lines(ROOT/f"manifests/{stage}.jsonl"):
        ident,q=item["item_id"],item["question"]
        base=read(ROOT/f"baseline/{stage}/{ident}.json")
        cs=base["candidates"];texts={k:x["reply"] for k,x in cs.items()}
        pair=prepare_pair(ident,texts)
        assert base["question"]==q and base["pair"]==pair and set(cs)==set(pair["used"])
        path=ROOT/f"referee/{stage}/{ident}.J.json"
        assert path.exists()==bool(pair["order"])
        j=read(path) if path.exists() else None
        if j:assert j["messages"]==messages(q,pair,texts) and j["item_id"]==ident
        src,reason=verdict(q,pair,j["reply"] if j else "")
        prev=pair["incumbent"]
        fresh_b=explicit_value(texts["B"])
        if stage=="fresh" and fresh_b is None and "B" in (prev,src):
            key=hashlib.sha256((q+"\n"+texts["B"]).encode()).hexdigest()
            queue[key]=dict(key=key,question=q,reply=texts["B"])
            if manual.get(key) is not None:fresh_b=Fraction(manual[key])
        if action=="queue":continue
        gold,bgrade=refs[ident]
        def correct(k):
            if k=="B":
                return bgrade if bgrade is not None else int(fresh_b==gold)
            return int(num(texts[k])==gold)
        row=dict(item_id=ident,gold=str(gold),trigger=int(bool(j)),close_trigger=int(bool(j) and pair["close"]),
                 reason=reason,incumbent_source=prev,full_source=src,baseline=correct(prev),full=correct(src),
                 close=correct(src if pair["close"] else prev),extra_input=j["input_tokens"] if j else 0,
                 extra_output=j["output_tokens"] if j else 0)
        if j:
            rival=next(k for k in pair["order"] if k!=prev)
            row["rival_source"]=rival;row["rival_correct"]=correct(rival)
            if src!=prev:transitions[(correct(prev),correct(src))]+=1
            reasons[reason]+=1
        else:
            row["rival_source"]="";row["rival_correct"]=""
        for strategy,count in totals.items():
            invoked=j is not None and (strategy=="full" or (strategy=="close" and pair["close"]))
            count["calls"]+=len(cs)+int(invoked)
            for field in ("input_tokens","output_tokens"):
                count[field]+=sum(v[field] for v in cs.values())+(j[field] if invoked else 0)
            count["audit_calls"]+=int(invoked)
        rowset.append(row)
    if action=="queue":
        (folder/"format_queue.jsonl").write_bytes(encode_lines(queue[k] for k in sorted(queue)))
        print(stage,"masked format exceptions",len(queue));return
    assert set(manual)==set(queue) and len(refs)==len(rowset)
    scores={s:sum(r[s] for r in rowset) for s in totals}
    if stage in ("svamp","gsm_test"):
        assert scores["baseline"]=={"svamp":947,"gsm_test":634}[stage]
    write_csv(folder/"items.csv",rowset)
    out=dict(n=len(rowset), scores=scores,paired={s:compare(rowset,"baseline",s) for s in ("full","close")},
             totals=totals,reasons=reasons,switched_wrong_to_wrong=transitions[(0,0)],
             opportunities=sum(r["baseline"]==0 and r["rival_correct"]==1 for r in rowset),format_checked=len(queue))
    save(folder/"summary.json",out)
    print(stage,len(rowset),scores,dict(reasons),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["queue","score"])
    parser.add_argument("stage",choices=STAGES)
    args=parser.parse_args()
    evaluate(args.stage,args.action)
