"""Run the first-difference referee with historical or fresh disjoint candidates."""
import argparse
import fcntl
import hashlib
import json
import random
from pathlib import Path

from ..analyze import json_lines
from .adaptive_external import encode_lines, frozen
from .adaptive_vote import SAMPLES
from .consensus import MODEL, read, save
from .first_difference import INSTRUCTION, SYSTEM, messages, need_samples, need_sixth, prepare_pair

ROOT=Path("experiments/divergence_review")
SV=Path("experiments/adaptive_review")
WS=Path("experiments/worksheet_review")
STAGES=("svamp","gsm_test","fresh")


def prepare():
    import pyarrow.parquet as pq
    old=Path("experiments/evidence_review/manifests")
    history=[Path("data/manifests/pilot.jsonl"),Path("data/manifests/test.jsonl"),old/"dev.jsonl",old/"holdout.jsonl",
             Path("experiments/blind_consensus/manifest.jsonl"),WS/"manifests/dev.jsonl",WS/"manifests/test.jsonl",
             SV/"manifest.jsonl"]
    normalize=lambda s:" ".join(s.casefold().split())
    seen={normalize(r["question"]) for f in history for r in json_lines(f)}
    source,=Path("data/source/main").glob("train-*.parquet")
    rows=pq.read_table(source).to_pylist()
    indices=list(range(len(rows)))
    random.Random(7512).shuffle(indices)
    fresh,refs=[],[]
    for i in indices:
        row=rows[i]
        query=normalize(row["question"])
        if query in seen: continue
        seen.add(query)
        ident=f"train-{i}"
        fresh.append(dict(item_id=ident,question=row["question"]))
        refs.append(dict(item_id=ident,gold=row["answer"].rsplit("####",1)[1].strip().replace(",","")))
        if len(fresh)==512: break
    assert len(fresh)==512
    for stage,path in [("svamp",SV/"manifest.jsonl"),("gsm_test",WS/"manifests/test.jsonl")]:
        frozen(ROOT/f"manifests/{stage}.jsonl",path.read_bytes())
    frozen(ROOT/"manifests/fresh.jsonl",encode_lines(fresh))
    frozen(ROOT/"scoring/fresh.jsonl",encode_lines(refs))
    previous=read(SV/"protocol.json")
    cfg=dict(stages=list(STAGES),fresh_seed=7512,model_revision=previous["model_revision"],system=previous["system"],
             prompts=previous["prompts"],referee_system=SYSTEM,referee_prompt=INSTRUCTION,
             primary="All eligible pairs: change in final numeric accuracy vs saved deadlock (947/634) method; fresh 512 for independent project-level evaluation.",
             secondary="Same referee limited to absolute vote-count margin <=1; assessed separately, with actual logical token totals.",
             pair="Incumbent vs strongest different readable number among actually consumed replies; deterministic chronological tiebreak; representative is first member. Mask order by hash of ID.",
             rule="Exact supporting quote and nonempty difference/check required. Keep incumbent on missing or inconclusive verdict. Never introduce a new numerical answer.",
             settings=dict(greedy_temperature=0,base_max_tokens=512,referee_max_tokens=288,top_p=.95,sample_temperature=.7,sample_seed="7512 + train row index",fresh_samples=3),
             stop="No prompt updates after freeze. All three stages reported, including any regressions.")
    frozen(ROOT/"protocol.json",(json.dumps(cfg,indent=2)+"\n").encode())


def expand(h):
    out={k:h[k] for k in ("B","R","V") if k in h}
    if "S" in h:
        for k,x in zip(SAMPLES,h["S"]["samples"]):
            out[k]={**x,"input_tokens":h["S"]["input_tokens"]}
    return out


def texts(h):
    return {k:x["reply"] for k,x in expand(h).items()}


def candidates(stage, ident):
    if stage=="svamp": root=SV/"runs"
    elif stage=="gsm_test": root=WS/"runs/test"
    else: root=ROOT/"fresh_raw"
    h={}
    for k in ("B","R","S","V"):
        if k=="S" and not need_samples(texts(h)): continue
        if k=="V" and not need_sixth(texts(h)): continue
        h[k]=read(root/f"{ident}.{k}.json")
        assert h[k]["item_id"]==ident
    return expand(h)


def run():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import torch,vllm
    cfg=read(ROOT/"protocol.json")
    lock=(ROOT/".run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    eos=read(MODEL/"generation_config.json")["eos_token_id"]
    engine_args=dict(dtype="bfloat16",max_model_len=4096,max_num_seqs=64,kv_cache_memory_bytes=1536*1024**2,
                     enforce_eager=True,seed=7506,generation_config="vllm",gpu_memory_utilization=.30)
    engine=LLM(model=str(MODEL),**engine_args)
    save(ROOT/"runtime.json",dict(vllm=vllm.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),engine=engine_args))
    def generate(tasks,k):
        if not tasks:return
        prompts=[];params=[]
        for ident,path,msg in tasks:
            ids=tokenizer.apply_chat_template(msg,tokenize=True,add_generation_prompt=True)
            limit=288 if k=="J" else 512
            assert len(ids)+limit<=4096
            prompts.append(dict(prompt_token_ids=ids))
            sampling=dict(temperature=0,max_tokens=limit,stop_token_ids=eos)
            if k=="S":sampling.update(temperature=.7,top_p=.95,n=3,seed=7512+int(ident.split("-")[-1]))
            params.append(SamplingParams(**sampling))
        outs=engine.generate(prompts,params,use_tqdm=False)
        for (ident,path,msg),result in zip(tasks,outs,strict=True):
            samples=[dict(reply=g.text,output_tokens=len(g.token_ids),stop=g.finish_reason)
                     for g in sorted(result.outputs,key=lambda g:g.index)]
            row=dict(item_id=ident,condition=k,messages=msg,input_tokens=len(result.prompt_token_ids))
            if k=="S":
                assert len(samples)==3
                row["samples"]=samples
            else: row.update(samples[0])
            save(path,row)
    def collect(group,k,builder,folder):
        tasks=[]
        for item in group:
            ident=item["item_id"]
            msg=builder(item)
            path=folder/f"{ident}.{k}.json"
            if msg is None:
                assert not path.exists()
            elif path.exists():
                assert read(path)["messages"]==msg
            else: tasks.append((ident,path,msg))
        generate(tasks,k)
    for stage in STAGES:
        items=json_lines(ROOT/f"manifests/{stage}.jsonl")
        for offset in range(0,len(items),48):
            group=items[offset:offset+48]
            if stage=="fresh":
                raw=ROOT/"fresh_raw"
                for k in ("B","R","S","V"):
                    def solver(item):
                        ident=item["item_id"]
                        if k in ("S","V"):
                            h={key:read(raw/f"{ident}.{key}.json") for key in ("B","R")}
                            if k=="S" and not need_samples(texts(h)):return None
                            if k=="V":
                                s=raw/f"{ident}.S.json"
                                if s.exists():h["S"]=read(s)
                                if not need_sixth(texts(h)):return None
                        prompt=cfg["prompts"]["B" if k=="S" else k]
                        return [dict(role="system",content=cfg["system"]),dict(role="user",content=item["question"]+"\n\n"+prompt)]
                    collect(group,k,solver,raw)
            def referee(item):
                ident=item["item_id"]
                h=candidates(stage,ident)
                replies={key:x["reply"] for key,x in h.items()}
                pair=prepare_pair(ident,replies)
                assert set(pair["used"])==set(h)
                compact={key:{f:x[f] for f in ("reply","input_tokens","output_tokens")} for key,x in h.items()}
                save(ROOT/f"baseline/{stage}/{ident}.json",dict(item_id=ident,question=item["question"],pair=pair,candidates=compact))
                if pair["order"]:return messages(item["question"],pair,replies)
                return None
            collect(group,"J",referee,ROOT/"referee"/stage)
            print(stage,min(offset+len(group),len(items)),"/",len(items),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run"])
    action=parser.parse_args().action
    (prepare if action=="prepare" else run)()
