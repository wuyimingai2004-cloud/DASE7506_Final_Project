"""Pair the Astra teacher and its student with frozen Qwen predictions on identical questions."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ..analyze import write_csv
from ..verification.worksheet_score import compare, explicit_value
from .astra_teacher import EFFORT, MODEL, PRIOR, ROOT, STAGES, batch_jobs, rows_for
from .study import encode_lines, frozen, json_lines, manifest, read, save

ARMS=("astra","matched_qwen")


def predictions(stage):
    rows={}
    for name,idx,questions in batch_jobs(stage):
        path=ROOT/"batches"/name/f"{idx:03}.json"
        data=read(path)
        assert data["model"]==MODEL and data["effort"]==EFFORT
        assert [r["item_id"] for r in questions]==[r["id"] for r in data["solutions"]]
        rows.update({r["id"]:r for r in data["solutions"]})
    assert len(rows)==len(rows_for(stage))
    return rows


def prior_scores(stage):
    with (PRIOR/"analysis"/stage/"items.csv").open() as stream:
        return {r["item_id"]:r for r in csv.DictReader(stream)}


def selection():
    p=predictions("train")
    prev=json_lines(PRIOR/"targets.jsonl")
    refs={r["item_id"]:Fraction(r["gold"]) for r in json_lines(PRIOR/"refs/train.jsonl")}
    selected={arm:[] for arm in ARMS}
    excluded=[]
    for r in prev:
        key=r["item_id"]
        x=p[key]
        if Fraction(x["answer"].replace(",",""))!=refs[key]:
            excluded.append(key);continue
        for arm,reply in (("astra",x["work"].strip()+"\n\nFinal answer: "+x["answer"].strip()),("matched_qwen",r["distilled"])):
            selected[arm].append(dict(item_id=key,question=r["question"],distilled=reply))
    assert len(prev)==len(p)==483
    for arm in ARMS:
        # The original frozen study resolves its data relative to cwd. Give each new
        # arm an isolated run root and reuse its exact fitting and inference code.
        base=view(arm)
        frozen(base/"targets.jsonl",encode_lines(selected[arm]))
        frozen(base/"protocol.json",(PRIOR/"protocol.json").read_bytes())
        for stage in ("held","svamp"):
            frozen(base/f"manifests/{stage}.jsonl",(PRIOR/f"manifests/{stage}.jsonl").read_bytes())
    save(ROOT/"selection.json",dict(total=len(prev),retained=len(selected["astra"]),excluded=excluded))
    print("matched training IDs",len(selected["astra"]),"/",len(prev),flush=True)


def view(arm):
    return ROOT/"students"/arm/"experiments/solver_distillation"


def run_student(arm,action):
    assert arm in ARMS and action in ("fit","predict")
    if arm=="matched_qwen" and read(ROOT/"selection.json")["retained"]==483:
        print("Matched Qwen data identical; using frozen predictions",flush=True);return
    module="train" if action=="fit" else "generate"
    env={**os.environ,"PYTHONPATH":str(Path("src").resolve()),"HF_HUB_OFFLINE":"1",
         "VLLM_NO_USAGE_STATS":"1","OMP_NUM_THREADS":"3","TOKENIZERS_PARALLELISM":"false"}
    subprocess.run([sys.executable,"-u","-m",f"gsm8k_review.distillation.{module}","distilled"],
                   cwd=ROOT/"students"/arm,env=env,check=True)


def teacher_scores():
    output={}
    for stage in ("held","svamp"):
        pred=predictions(stage)
        old=prior_scores(stage)
        cases=[]
        for ident,x in pred.items():
            r=old[ident]
            cases.append(dict(item_id=ident,gold=r["gold"],astra_value=x["answer"],
                 astra=int(Fraction(x["answer"].replace(",",""))==Fraction(r["gold"])),base=int(r["base"]),
                 teacher=int(r["teacher"]),distilled=int(r["distilled"])))
        write_csv(ROOT/f"teacher_{stage}.csv",cases)
        output[stage]=dict(n=len(cases),scores={a:sum(v[a] for v in cases) for a in ("astra","teacher","base","distilled")},
                           paired=compare(cases,"teacher","astra"))
    save(ROOT/"teacher_scores.json",output)
    print(output,flush=True)


def students(mode):
    identical=read(ROOT/"selection.json")["retained"]==483
    for stage in ("held","svamp"):
        folder=ROOT/"analysis"/stage
        folder.mkdir(parents=True,exist_ok=True)
        decision_path=folder/"decisions.jsonl"
        decisions={r["key"]:r["value"] for r in json_lines(decision_path)} if decision_path.exists() else {}
        queue={};rows=[];totals={a:Counter() for a in ARMS}
        old=prior_scores(stage) if mode=="score" else {}
        for it in manifest(stage):
            ident=it["item_id"]
            row=dict(item_id=ident)
            if mode=="score":
                row.update({a:int(old[ident][a]) for a in ("base","teacher","distilled","official")})
                row["gold"]=old[ident]["gold"]
            for arm in ARMS:
                base=PRIOR if arm=="matched_qwen" and identical else view(arm)
                v=read(base/f"outputs/{stage}/{ident}.distilled.json")
                totals[arm].update(input_tokens=v["input_tokens"],output_tokens=v["output_tokens"])
                if arm=="matched_qwen" and identical:
                    if mode=="score": row[arm]=row["distilled"]
                    continue
                value=explicit_value(v["reply"])
                if value is None:
                    key=hashlib.sha256((it["question"]+"\n"+v["reply"]).encode()).hexdigest()
                    queue[key]=dict(key=key,question=it["question"],reply=v["reply"])
                    if decisions.get(key) is not None:value=Fraction(decisions[key])
                if mode=="score":
                    row[arm+"_value"]="" if value is None else str(value)
                    row[arm]=int(value==Fraction(row["gold"]))
            rows.append(row)
        frozen(folder/"format_queue.jsonl",encode_lines(queue[k] for k in sorted(queue)))
        if mode=="queue":
            print(stage,"format queue",len(queue));continue
        assert set(decisions)==set(queue)
        sources=("base","teacher","distilled","official","matched_qwen","astra")
        summary=dict(n=len(rows),scores={a:sum(r[a] for r in rows) for a in sources},
                     paired={a:compare(rows,a,"astra") for a in sources if a!="astra"},costs=totals)
        write_csv(folder/"items.csv",rows)
        save(folder/"summary.json",summary)
        print(stage,summary["scores"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("select","teacher","queue","score","fit","predict"))
    parser.add_argument("arm",choices=ARMS,nargs="?")
    args=parser.parse_args()
    if args.action=="select":selection()
    elif args.action=="teacher":teacher_scores()
    elif args.action in ("fit","predict"):run_student(args.arm,args.action)
    else:students(args.action)
