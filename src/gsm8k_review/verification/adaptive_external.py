"""Frozen external validation on the authors' complete SVAMP challenge set."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

from ..analyze import json_lines
from .adaptive_vote import SAMPLES, route
from .consensus import MODEL, decide, num, read, save

ROOT = Path("experiments/adaptive_review")
DATA_SHA = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
REVISION = "78e727689e1c1bebfc4be39c446898e8e10b0518"


def frozen(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def encode_lines(rows):
    return "".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows).encode()


def prepare():
    from fractions import Fraction
    source = ROOT / "source/SVAMP.json"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == DATA_SHA
    data = read(source)
    prior = read(Path("experiments/blind_consensus/protocol.json"))
    items, refs = [], []
    for row in data:
        body = " ".join(row["Body"].split())
        question = body + " " + " ".join(row["Question"].split())
        items.append(dict(item_id=row["ID"], question=question))
        refs.append(dict(item_id=row["ID"], gold=str(Fraction(str(row["Answer"]))),
                         body_group=hashlib.sha256(body.casefold().encode()).hexdigest()[:20], operation=row["Type"]))
    assert len(items) == len({x["item_id"] for x in items}) == len({x["question"] for x in items}) == 1000
    hashes = {"manifest":frozen(ROOT/"manifest.jsonl",encode_lines(items)),
              "reference":frozen(ROOT/"scoring/reference.jsonl",encode_lines(refs))}
    cfg = dict(dataset="SVAMP", source_revision=REVISION, source_sha256=DATA_SHA, count=1000, sha256=hashes,
        model_revision=prior["model_revision"], system=prior["system"], prompts={k:prior["prompts"][k] for k in ("B","C","R","V")},
        sampling=dict(temperature=0.7,top_p=0.95,n=3,seed="7510 + numerical row ID",max_tokens=512),
        primary="Adaptive rule minus prior gated prose review; paired numerical exact match on all 1000 official IDs.",
        secondary="Initial, ordinary review, three-sample vote and fixed five. Paired changes, logical completions and output tokens.",
        rule="Stop on readable B=R. Otherwise vote over B,R and three B-prompt samples. A unique plurality of at least two wins; tie or no supported number returns B.",
        scoring="Use the prior text reader and masked transcription of exceptions. Answers are graded numerically, separately from routing. No reference or equation is given to generation.",
        intervals="Newcombe matched-pairs interval; also bootstrap exact normalized Body clusters with seed 7510 and 10000 draws.",
        stop="One pass over the complete external set. No threshold or prompt changes after freezing.")
    frozen(ROOT/"protocol.json",(json.dumps(cfg,indent=2)+"\n").encode())


def messages(key, question, history, cfg):
    prompt = cfg["prompts"]["B" if key in ("C","S") else key]
    first = [dict(role="system",content=cfg["system"]),dict(role="user",content=question+"\n\n"+prompt)]
    if key == "C":
        return first+[dict(role="assistant",content=history["B"]["reply"]),dict(role="user",content=cfg["prompts"]["C"])]
    if key == "V" and decide(history["B"]["reply"],history["R"]["reply"])[0] is not None:
        return None
    return first


def strategy_records(h):
    replies = {k:h[k]["reply"] for k in ("B","R","C","V") if k in h}
    replies.update({k:x["reply"] for k,x in zip(SAMPLES,h["S"]["samples"])})
    selected = route(replies)
    old, reason = decide(replies["B"],replies["R"],replies.get("V"))
    selected["old"] = old, ("B","R","V") if "V" in h else ("B","R")
    selected["ordinary"] = "C", ("B","C")
    return replies, selected, reason


def generate():
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    cfg = read(ROOT/"protocol.json")
    assert hashlib.sha256((ROOT/"manifest.jsonl").read_bytes()).hexdigest() == cfg["sha256"]["manifest"]
    items = json_lines(ROOT/"manifest.jsonl")
    dest = ROOT/"runs"
    dest.mkdir(exist_ok=True)
    lock = (dest/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = read(MODEL/"generation_config.json")["eos_token_id"]
    args = dict(dtype="bfloat16",max_model_len=4096,max_num_seqs=64,kv_cache_memory_bytes=1536*1024**2,
                enforce_eager=True,seed=7506,generation_config="vllm",gpu_memory_utilization=0.30)
    engine = LLM(model=str(MODEL),**args)
    greedy = SamplingParams(temperature=0,max_tokens=512,stop_token_ids=eos)
    save(ROOT/"runtime.json",dict(model=str(MODEL),torch=torch.__version__,vllm=vllm.__version__,
         gpu=torch.cuda.get_device_name(),engine=args,group_size=40))
    for offset in range(0,len(items),40):
        group = items[offset:offset+40]
        histories = {x["item_id"]:{} for x in group}
        # Generate disputed samples first; extra samples for agreements serve fixed-budget controls.
        for key, sample_agreement in [("B",None),("R",None),("S",False),("V",None),("S",True),("C",None)]:
            tasks, prompts = [], []
            for item in group:
                ident = item["item_id"]
                h = histories[ident]
                if key == "S":
                    b,r = num(h["B"]["reply"]),num(h["R"]["reply"])
                    if (b is not None and b == r) != sample_agreement:
                        continue
                msg = messages(key,item["question"],h,cfg)
                path = dest/f"{ident}.{key}.json"
                if msg is None:
                    assert not path.exists()
                    continue
                if path.exists():
                    row = read(path)
                    assert row["messages"] == msg and row["item_id"] == ident
                    h[key] = row
                    continue
                ids = tokenizer.apply_chat_template(msg,tokenize=True,add_generation_prompt=True)
                assert len(ids)+512 <= 4096
                tasks.append((ident,path,msg))
                prompts.append(dict(prompt_token_ids=ids))
            if not tasks:
                continue
            params = greedy
            if key == "S":
                params = [SamplingParams(temperature=0.7,top_p=0.95,n=3,max_tokens=512,stop_token_ids=eos,
                          seed=7510+int(ident.split("-")[-1])) for ident,_,_ in tasks]
            start = perf_counter()
            outputs = engine.generate(prompts,params,use_tqdm=False)
            elapsed = perf_counter()-start
            for (ident,path,msg),out in zip(tasks,outputs,strict=True):
                samples = [dict(reply=g.text,output_tokens=len(g.token_ids),stop=g.finish_reason)
                           for g in sorted(out.outputs,key=lambda g:g.index)]
                row = dict(item_id=ident,condition=key,messages=msg,input_tokens=len(out.prompt_token_ids),
                           batch_seconds=elapsed,batch_n=len(tasks))
                if key == "S":
                    assert len(samples) == 3
                    row["samples"] = samples
                else:
                    row.update(samples[0])
                save(path,row)
                histories[ident][key]=row
        for ident,h in histories.items():
            _, selected, reason = strategy_records(h)
            save(dest/f"{ident}.decision.json",dict(policies=selected,old_reason=reason))
        print(f"{offset+len(group)}/{len(items)}",flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["prepare","generate"])
    action=cli.parse_args().action
    (prepare if action=="prepare" else generate)()
