"""Run and score the pre-unblinding terminal-format sensitivity analysis."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl

from ..analyze import json_lines, write_csv
from ..scoring import paired_counts
from .policy import adjudication_messages
from .terminal import compare, decide

ROOT=Path("experiments/evidence_review")


def load(path):
    return json.loads(path.read_text())


def save(path,row):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)


def collect(stage,model_path):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    raw=ROOT/"runs"/stage
    dest=ROOT/"terminal"/"runs"/stage
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    items=json_lines(ROOT/f"manifests/{stage}.jsonl")
    env=load(ROOT/"inference.json")
    system=load(ROOT/"protocol.json")["system"]
    engine=None
    for k in range(0,len(items),10):
        group=items[k:k+10]
        pending=[]
        for item in group:
            i=item["item_id"]
            b,r=[load(raw/f"{i}.{c}.json")["reply"] for c in "BR"]
            if not compare(b,r):
                continue
            msg=adjudication_messages(system,item["question"],b)
            old,new=raw/f"{i}.J.json",dest/f"{i}.J.json"
            if old.exists() or new.exists():
                existing=load(old if old.exists() else new)
                assert existing["messages"]==msg
            else:
                pending.append((i,msg))
        if pending and engine is None:
            assert torch.cuda.get_device_name()==env["device"]
            tk=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
            engine=LLM(model=str(model_path),dtype=env["dtype"],max_model_len=4096,max_num_seqs=10,
                       kv_cache_memory_bytes=env["kv_cache_bytes"],enforce_eager=True,seed=7506,
                       generation_config="vllm",gpu_memory_utilization=0.30)
            params=SamplingParams(temperature=0,max_tokens=512,stop_token_ids=env["stop_ids"])
        if pending:
            inputs=[dict(prompt_token_ids=tk.apply_chat_template(m,tokenize=True,add_generation_prompt=True)) for _,m in pending]
            assert all(len(x["prompt_token_ids"])+512<=4096 for x in inputs)
            t=perf_counter()
            outputs=engine.generate(inputs,params,use_tqdm=False)
            sec=perf_counter()-t
            for (i,msg),out in zip(pending,outputs,strict=True):
                g=out.outputs[0]
                save(dest/f"{i}.J.json",dict(item_id=i,messages=msg,reply=g.text,stop=g.finish_reason,
                     input_tokens=len(out.prompt_token_ids),output_tokens=len(g.token_ids),batch_n=len(pending),batch_seconds=sec))
        for item in group:
            i=item["item_id"]
            b,r=[load(raw/f"{i}.{c}.json")["reply"] for c in "BR"]
            j=None
            location=None
            if compare(b,r):
                old=raw/f"{i}.J.json"
                location="original" if old.exists() else "terminal"
                j=load(old if old.exists() else dest/f"{i}.J.json")["reply"]
            chosen,reason=decide(b,r,j)
            save(dest/f"{i}.D.json",dict(item_id=i,source=chosen,reason=reason,judge_location=location,
                 selected_sha256=hashlib.sha256((b if chosen=="B" else r).encode()).hexdigest()))


def score(stage):
    import csv
    base=ROOT/"analysis"/stage
    src=ROOT/"runs"/stage
    alt=ROOT/"terminal"/"runs"/stage
    dest=ROOT/"terminal"/"analysis"/stage
    dest.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((base/"item_scores.csv").open()))
    assert "B_numeric" in rows[0], "Finish blinded format decisions first."
    gates=Counter()
    costs=Counter()
    for row in rows:
        i=row["item_id"]
        decision=load(alt/f"{i}.D.json")
        chosen=decision["source"]
        b,r=[load(src/f"{i}.{c}.json") for c in "BR"]
        generations=[b,r]
        j=None
        if decision["judge_location"]:
            where=src if decision["judge_location"]=="original" else alt
            j=load(where/f"{i}.J.json")
            generations.append(j)
        assert compare(b["reply"],r["reply"])==bool(j)
        assert decide(b["reply"],r["reply"],j["reply"] if j else None)==(chosen,decision["reason"])
        assert hashlib.sha256((b if chosen=="B" else r)["reply"].encode()).hexdigest()==decision["selected_sha256"]
        costs["calls"]+=len(generations)
        for g in generations:
            costs["inputs"]+=g["input_tokens"]
            costs["outputs"]+=g["output_tokens"]
            costs["seconds"]+=g["batch_seconds"]/g["batch_n"]
        gates[decision["reason"]]+=1
        row["terminal_source"]=chosen
        row["terminal_reason"]=decision["reason"]
        for mode in ("strict","numeric"):
            row["T_"+mode]=row[chosen+"_"+mode]
    pairs={}
    for mode in ("strict","numeric"):
        for first in "BCDR":
            cells=Counter((int(x[first+"_"+mode]),int(x["T_"+mode])) for x in rows)
            pairs[mode+" "+first+"->T"]=paired_counts(*(cells[k] for k in [(1,1),(1,0),(0,1),(0,0)]))
    scores={m:sum(int(x["T_"+m]) for x in rows) for m in ("strict","numeric")}
    write_csv(dest/"item_scores.csv",rows)
    save(dest/"summary.json",dict(n=len(rows),scores=scores,paired=pairs,gate=gates,
         cost_per_item={k:v/len(rows) for k,v in costs.items()}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["collect","score"])
    ap.add_argument("stage",choices=["dev","holdout"])
    ap.add_argument("--model",type=Path)
    args=ap.parse_args()
    if args.action=="score":
        score(args.stage)
    else:
        if not args.model: ap.error("collect requires --model")
        collect(args.stage,args.model)
