"""Timings for a fixed five-answer vote and its exact stopping rule on one GPU."""
import hashlib
import random
from time import perf_counter

from gsm8k_review.analyze import json_lines
from gsm8k_review.verification.adaptive_external import ROOT
from gsm8k_review.verification.adaptive_vote import FIVE, winner
from gsm8k_review.verification.consensus import MODEL, num, read, save
from gsm8k_review.verification.review_budget import short_vote


def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    cfg=read(ROOT/"protocol.json")
    selected=random.Random(7511).sample(json_lines(ROOT/"manifest.jsonl"),96)
    out=ROOT/"timing"
    out.mkdir(exist_ok=True)
    ids=[x["item_id"] for x in selected]
    save(out/"design.json",dict(item_ids=ids,seed=7511,block=12,order="fixed first in even blocks; early first in odd blocks",
         unit="elapsed synchronous engine time, including dispatch and routing, with the same pretokenized inputs",
         seed_rule="sample slots use 900000 + 10 * numeric ID + slot; greedy B,R reuse the historical prompts",
         cache="persistent prefix caching off in both schedules",primary="total warm wall time across all eight blocks"))
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    eos=read(MODEL/"generation_config.json")["eos_token_id"]
    engine=LLM(model=str(MODEL),dtype="bfloat16",max_model_len=4096,max_num_seqs=64,
               kv_cache_memory_bytes=1536*1024**2,enforce_eager=True,seed=7506,
               enable_prefix_caching=False,generation_config="vllm",gpu_memory_utilization=.30)
    greedy=SamplingParams(temperature=0,max_tokens=512,stop_token_ids=eos)
    def tokens(q,k):
        msgs=[dict(role="system",content=cfg["system"]),dict(role="user",content=q+"\n\n"+cfg["prompts"][k])]
        return tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
    encoded={i["item_id"]:{k:tokens(i["question"],k) for k in ("B","R")} for i in selected}
    engine.generate([dict(prompt_token_ids=tokens("Two plus one equals how many?","B"))]*12,
                    SamplingParams(temperature=0,max_tokens=48,stop_token_ids=eos),use_tqdm=False)
    def measure(group,early):
        h={i:{} for i in group}
        def call(tasks):
            if not tasks:
                return
            prompts=[];params=[]
            for i,k in tasks:
                prompts.append(dict(prompt_token_ids=encoded[i]["R" if k=="R" else "B"]))
                params.append(greedy if k in ("B","R") else SamplingParams(temperature=.7,top_p=.95,max_tokens=512,
                              stop_token_ids=eos,seed=900000+10*int(i.split("-")[-1])+int(k[1])))
            for (i,k),response in zip(tasks,engine.generate(prompts,params,use_tqdm=False),strict=True):
                a=response.outputs[0]
                h[i][k]=dict(value=str(num(a.text)) if num(a.text) is not None else None,
                             output_tokens=len(a.token_ids),sha=hashlib.sha256(a.text.encode()).hexdigest(),reply=a.text)
        torch.cuda.synchronize()
        start=perf_counter()
        if early:
            call([(i,k) for i in group for k in FIVE[:3]])
            for k in FIVE[3:]:
                todo=[]
                for i in group:
                    values={x:num(h[i][x]["reply"]) if x in h[i] else None for x in FIVE}
                    if len(short_vote(values,FIVE,"B")[1])>len(h[i]):
                        todo.append((i,k))
                call(todo)
        else:
            call([(i,k) for i in group for k in FIVE])
        chosen={}
        for i in group:
            values={k:num(h[i][k]["reply"]) if k in h[i] else None for k in FIVE}
            src=short_vote(values,FIVE,"B")[0] if early else winner(values,FIVE,2)
            chosen[i]=src
        torch.cuda.synchronize()
        return dict(seconds=perf_counter()-start,rows=h,chosen=chosen)
    for start in range(0,len(ids),12):
        block=start//12
        path=out/f"block-{block}.json"
        if path.exists():
            assert read(path)["ids"]==ids[start:start+12]
            continue
        results={}
        for name in (("fixed","early") if block%2==0 else ("early","fixed")):
            results[name]=measure(ids[start:start+12],name=="early")
        save(path,dict(ids=ids[start:start+12],**results))
        print("timing block",block+1,"/ 8",flush=True)


if __name__=="__main__":
    main()
