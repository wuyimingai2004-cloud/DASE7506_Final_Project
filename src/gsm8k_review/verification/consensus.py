"""Prospective replication with blind numerical corroboration on 200 unused test items."""
import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import fcntl

from ..analyze import json_lines, write_csv
from ..scoring import paired_counts,parse
from .policy import INDEPENDENT,routed_number
from .terminal import canonical

ROOT=Path("experiments/blind_consensus")
MODEL=Path(os.environ.get("QWEN_MODEL_DIR", "models/Qwen2.5-3B-Instruct")).resolve()
THIRD="""Solve the following problem yourself. Track each quantity and its units. Check which quantity is being asked for, and verify your answer by substituting it back or doing the arithmetic in a second way. Keep your working brief. End with one line in the form “Final answer: <number>”."""

def read(path):
    return json.loads(path.read_text())


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def num(text):
    return routed_number(canonical(text))


def decide(b,r,v=None):
    bn,rn=num(b),num(r)
    if rn is None:
        return "B","candidate_unparseable"
    if bn==rn:
        return "B","agreement"
    if v is None:
        return None,"needs_third"
    if num(v)==rn:
        return "R","corroborated"
    return "B","third_not_supporting"


def prepare():
    import pyarrow.parquet as pq
    from ..prepare import freeze,jsonl
    old=Path("experiments/evidence_review")
    used=set()
    for f in [Path("data/manifests/pilot.jsonl"),Path("data/manifests/test.jsonl"),
              old/"manifests/dev.jsonl",old/"manifests/holdout.jsonl"]:
        used.update(r["question"].strip() for r in json_lines(f))
    src,=Path("data/source/main").glob("test-*.parquet")
    rows=pq.read_table(src).to_pylist()
    eligible=[i for i,x in enumerate(rows) if x["question"].strip() not in used]
    items,refs=[],[]
    for i in random.Random(7508).sample(eligible,len(eligible)):
        row=rows[i]; q=row["question"].strip()
        if q in used: continue
        used.add(q); ident=f"test-{i}"
        items.append(dict(item_id=ident,question=row["question"]))
        refs.append(dict(item_id=ident,gold=row["answer"].rsplit("####",1)[1].strip().replace(",","")))
        if len(items)==200: break
    assert len(items)==200
    h=freeze(ROOT/"manifest.jsonl",jsonl(items))
    freeze(ROOT/"scoring/reference.jsonl",jsonl(refs))
    prompts={k:(old/f"prompts/{k}.txt").read_text() for k in "BCR"}
    assert prompts["R"]==INDEPENDENT
    prompts["V"]=THIRD
    protocol=dict(seed=7508,manifest_sha256=h,prompts=prompts,model_revision=read(old/"protocol.json")["model_revision"],
        system=read(old/"protocol.json")["system"],primary="Numerical accuracy of consensus minus original B on all 200 fresh items.",
        stopping_rule="One fixed confirmatory sample; report all strategies regardless of direction.",count=200)
    freeze(ROOT/"protocol.json",(json.dumps(protocol,indent=2)+"\n").encode())


def messages(cond,q,h,cfg):
    ps=cfg["prompts"]
    first=[dict(role="system",content=cfg["system"]),dict(role="user",content=q+"\n\n"+ps["B" if cond=="C" else cond])]
    if cond=="C":
        return first+[dict(role="assistant",content=h["B"]["reply"]),dict(role="user",content=ps["C"])]
    if cond=="V" and decide(h["B"]["reply"],h["R"]["reply"])[0] is not None:
        return None
    return first


def run():
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    import torch,vllm
    cfg=read(ROOT/"protocol.json")
    assert hashlib.sha256((ROOT/"manifest.jsonl").read_bytes()).hexdigest()==cfg["manifest_sha256"]
    dest=ROOT/"runs";dest.mkdir(exist_ok=True)
    lock=(dest/".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    params=SamplingParams(temperature=0,max_tokens=512,stop_token_ids=read(MODEL/"generation_config.json")["eos_token_id"])
    args=dict(dtype="bfloat16",max_model_len=4096,max_num_seqs=10,kv_cache_memory_bytes=1536*1024**2,
              enforce_eager=True,seed=7506,generation_config="vllm",gpu_memory_utilization=0.30)
    save(ROOT/"inference.json",dict(vllm=vllm.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),engine=args,
        generation=dict(temperature=0,max_tokens=512,stop_ids=params.stop_token_ids)))
    engine=LLM(model=str(MODEL),**args)
    items=json_lines(ROOT/"manifest.jsonl")
    for offset in range(0,len(items),10):
        group=items[offset:offset+10]
        history={r["item_id"]:{} for r in group}
        for c in "BCRV":
            todo=[];inputs=[]
            for item in group:
                i=item["item_id"]; path=dest/f"{i}.{c}.json"
                m=messages(c,item["question"],history[i],cfg)
                if m is None:
                    assert not path.exists()
                    continue
                if path.exists():
                    row=read(path);assert row["messages"]==m;history[i][c]=row
                    continue
                ids=tk.apply_chat_template(m,tokenize=True,add_generation_prompt=True)
                assert len(ids)+512<=4096
                inputs.append(dict(prompt_token_ids=ids));todo.append((i,path,m))
            if not todo: continue
            start=perf_counter();outputs=engine.generate(inputs,params,use_tqdm=False);elapsed=perf_counter()-start
            for (i,path,m),out in zip(todo,outputs,strict=True):
                g=out.outputs[0]
                row=dict(item_id=i,condition=c,messages=m,reply=g.text,input_tokens=len(out.prompt_token_ids),
                         output_tokens=len(g.token_ids),stop=g.finish_reason,batch_n=len(todo),batch_seconds=elapsed)
                save(path,row);history[i][c]=row
        for i,h in history.items():
            source,reason=decide(h["B"]["reply"],h["R"]["reply"],h["V"]["reply"] if "V" in h else None)
            assert source
            save(dest/f"{i}.D.json",dict(item_id=i,source=source,reason=reason,reply=h[source]["reply"]))
        print(offset+len(group),"/",len(items),flush=True)


def score():
    dest=ROOT/"analysis";dest.mkdir(exist_ok=True)
    cfg=read(ROOT/"protocol.json");items=json_lines(ROOT/"manifest.jsonl")
    refs={r["item_id"]:Decimal(r["gold"]) for r in json_lines(ROOT/"scoring/reference.jsonl")}
    choicefile=dest/"format_decisions.jsonl"
    chosen={r["key"]:r["value"] for r in json_lines(choicefile)} if choicefile.exists() else {}
    rows=[];queue={};routes=Counter();cost={c:Counter() for c in "BCRD"}
    for item in items:
        i=item["item_id"];q=item["question"];h={}
        for c in "BCRV":
            msg=messages(c,q,h,cfg);path=ROOT/f"runs/{i}.{c}.json"
            assert path.exists()==(msg is not None)
            if msg is not None:
                h[c]=read(path);assert h[c]["messages"]==msg
        source,reason=decide(h["B"]["reply"],h["R"]["reply"],h["V"]["reply"] if "V" in h else None)
        stored=read(ROOT/f"runs/{i}.D.json")
        assert stored==dict(item_id=i,source=source,reason=reason,reply=h[source]["reply"])
        routes[reason]+=1
        row=dict(item_id=i,gold=str(refs[i]),source=source,reason=reason)
        for c in "BCR":
            text=h[c]["reply"];last,value,_=parse(text)
            row[c+"_strict"]=int(value==refs[i])
            if value is None:
                key=hashlib.sha256((q+"\n"+text).encode()).hexdigest()[:20]
                queue[key]=dict(key=key,question=q,reply=text,last=last)
                decision=chosen.get(key)
                value=Fraction(decision) if decision is not None else None
            row[c+"_numeric"]=int(value==refs[i])
        for m in ("strict","numeric"): row["D_"+m]=row[source+"_"+m]
        rows.append(row)
        for c,components in {"B":"B","C":"BC","R":"R","D":"BR"+("V" if "V" in h else "")}.items():
            for k in components:
                g=h[k];cost[c]["calls"]+=1;cost[c]["inputs"]+=g["input_tokens"];cost[c]["outputs"]+=g["output_tokens"]
                cost[c]["seconds"]+=g["batch_seconds"]/g["batch_n"]
    assert set(chosen)<=set(queue)
    (dest/"format_queue.jsonl").write_text("".join(json.dumps(queue[k],ensure_ascii=False)+"\n" for k in sorted(queue)))
    modes=("strict","numeric") if set(chosen)==set(queue) else ("strict",)
    scored=rows if "numeric" in modes else [{k:v for k,v in r.items() if not k.endswith("_numeric")} for r in rows]
    write_csv(dest/"item_scores.csv",scored)
    scores={m:{c:sum(r[c+"_"+m] for r in rows) for c in "BCRD"} for m in modes}
    paired={}
    for m in modes:
        for a,b in [("B","D"),("B","C"),("B","R"),("C","D"),("R","D")]:
            cells=Counter((r[a+"_"+m],r[b+"_"+m]) for r in rows)
            paired[m+" "+a+"->"+b]=paired_counts(*(cells[t] for t in [(1,1),(1,0),(0,1),(0,0)]))
    save(dest/"summary.json",dict(n=len(rows),gate=routes,scores=scores,paired=paired,exceptions=len(queue),
         reviewed=len(chosen),cost_per_item={c:{k:v/len(rows) for k,v in counts.items()} for c,counts in cost.items()}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("action",choices=["prepare","run","score"])
    {"prepare":prepare,"run":run,"score":score}[ap.parse_args().action]()
