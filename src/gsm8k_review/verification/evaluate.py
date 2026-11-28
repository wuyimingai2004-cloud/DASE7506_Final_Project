"""Score every matched answer and replay each routing decision from raw records."""
import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from ..analyze import json_lines, write_csv
from ..scoring import parse, paired_counts, check_examples
from .policy import adjudication_messages, needs_judge, select

ROOT = Path("experiments/evidence_review")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["dev","holdout"])
    stage=ap.parse_args().stage
    check_examples()
    dest=ROOT/"analysis"/stage
    dest.mkdir(parents=True,exist_ok=True)
    run=ROOT/"runs"/stage
    questions=json_lines(ROOT/f"manifests/{stage}.jsonl")
    refs={r["item_id"]:Decimal(r["gold"]) for r in json_lines(ROOT/f"scoring/{stage}.jsonl")}
    cfg=json.loads((ROOT/"protocol.json").read_text())
    prompts={k:(ROOT/f"prompts/{k}.txt").read_text() for k in "BCR"}
    rows,queue,gate,counts,cost=[],{},Counter(),Counter(),[]
    decisions_path=dest/"format_decisions.jsonl"
    decisions={r["key"]:r for r in json_lines(decisions_path)} if decisions_path.exists() else {}
    for item in questions:
        i,q=item["item_id"],item["question"]
        answers={c:json.loads((run/f"{i}.{c}.json").read_text()) for c in "BCRD"}
        b,c,r,d=[answers[k] for k in "BCRD"]
        assert all(v["run_id"]==d["run_id"] and v["item_id"]==i for v in answers.values())
        sysmsg={"role":"system","content":cfg["system"]}
        for cond,answer in (("B",b),("R",r)):
            assert answer["messages"]==[sysmsg,{"role":"user","content":q+"\n\n"+prompts[cond]}]
        assert c["messages"]==b["messages"]+[{"role":"assistant","content":b["reply"]},{"role":"user","content":prompts["C"]}]
        jfile=run/f"{i}.J.json"
        assert jfile.exists()==needs_judge(b["reply"],r["reply"])
        judge=json.loads(jfile.read_text()) if jfile.exists() else None
        if judge:
            assert judge["messages"]==adjudication_messages(cfg["system"],q,b["reply"])
            answers["J"]=judge
        chosen,reason=select(b["reply"],r["reply"],judge["reply"] if judge else None)
        assert (chosen,reason,answers[chosen]["reply"])==(d["source"],d["reason"],d["reply"])
        assert d["reply_hashes"]=={k:hashlib.sha256(v["reply"].encode()).hexdigest() for k,v in answers.items() if k!="D"}
        gate[reason]+=1
        row=dict(item_id=i,gold=str(refs[i]),source=chosen,reason=reason)
        for k in "BCR":
            reply=answers[k]["reply"]
            last,value,_=parse(reply)
            row[k+"_strict"]=int(value==refs[i])
            if value is None:
                key=hashlib.sha256((q+"\n"+reply).encode()).hexdigest()[:20]
                queue[key]=dict(key=key,question=q,reply=reply,last=last)
                selected=decisions.get(key,{}).get("value")
                value=Fraction(selected) if selected is not None else None
            row[k+"_numeric"]=int(value==refs[i])
        for mode in ("strict","numeric"):
            row["D_"+mode]=row[chosen+"_"+mode]
        rows.append(row)
        for strategy,components in {"B":[b],"C":[b,c],"R":[r],"D":[b,r]+([judge] if judge else [])}.items():
            counts[strategy]+=len(components)
            cost.append(dict(strategy=strategy,inputs=sum(t["input_tokens"] for t in components),
                          outputs=sum(t["output_tokens"] for t in components),
                          seconds=sum(t["batch_seconds"]/t["batch_n"] for t in components)))
    assert set(decisions)<=set(queue)
    (dest/"format_queue.jsonl").write_text("".join(json.dumps(queue[k],ensure_ascii=False)+"\n" for k in sorted(queue)))
    reviewed=set(queue)==set(decisions)
    modes=["strict","numeric"] if reviewed else ["strict"]
    score_rows = rows if reviewed else [{k:v for k,v in row.items() if not k.endswith("_numeric")} for row in rows]
    write_csv(dest/"item_scores.csv",score_rows)
    n=len(rows)
    scores={}
    pairs={}
    for mode in modes:
        scores[mode]={k:sum(row[k+"_"+mode] for row in rows) for k in "BCRD"}
        pairs[mode]={}
        for first,second in [("B","D"),("C","D"),("B","C"),("R","D")]:
            cells=Counter((row[first+"_"+mode],row[second+"_"+mode]) for row in rows)
            pairs[mode][first+"->"+second]=paired_counts(*(cells[k] for k in [(1,1),(1,0),(0,1),(0,0)]))
    costs=[]
    for strategy in "BCRD":
        cohort=[x for x in cost if x["strategy"]==strategy]
        costs.append(dict(strategy=strategy,calls=counts[strategy],calls_per_item=counts[strategy]/n,
                     **{k:sum(x[k] for x in cohort)/n for k in ("inputs","outputs","seconds")}))
    write_csv(dest/"strategy_cost.csv",costs)
    out=dict(stage=stage,n=n,format_exceptions=len(queue),exceptions_reviewed=len(decisions),
             scores=scores,paired=pairs,gate=gate,costs=costs)
    (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
