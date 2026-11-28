"""Time the recommended batch-capped policy against the prior and uncapped reviews."""
from time import perf_counter
from gsm8k_review.analyze import json_lines
from gsm8k_review.verification.adaptive_external import ROOT
from gsm8k_review.verification.adaptive_vote import SAMPLES, winner, FIVE
from gsm8k_review.verification.consensus import MODEL, num, decide, read, save


def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    cfg=read(ROOT/"protocol.json")
    ids=read(ROOT/"timing/design.json")["item_ids"]
    questions={x["item_id"]:x["question"] for x in json_lines(ROOT/"manifest.jsonl")}
    dest=ROOT/"timing/capped"
    design=dict(ids=ids,order=["old","budget","adaptive","adaptive","budget","old"],
                budget=48,initial_batch=96,seed="7510+ID; three sampled completions per disagreement",
                timing="Warm synchronous end-to-end engine dispatch with pretokenized inputs; batch across all 96 cases; prefix caching off.")
    save(dest/"design.json",design)
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    engine=LLM(model=str(MODEL),dtype="bfloat16",max_model_len=4096,max_num_seqs=64,
               kv_cache_memory_bytes=1536*1024**2,enforce_eager=True,seed=7506,
               enable_prefix_caching=False,generation_config="vllm",gpu_memory_utilization=.30)
    eos=read(MODEL/"generation_config.json")["eos_token_id"]
    greedy=SamplingParams(temperature=0,max_tokens=512,stop_token_ids=eos)
    def encode(q,prompt):
        msg=[dict(role="system",content=cfg["system"]),dict(role="user",content=q+"\n\n"+prompt)]
        return tk.apply_chat_template(msg,tokenize=True,add_generation_prompt=True)
    encoded={(i,k):encode(questions[i],cfg["prompts"][k]) for i in ids for k in ("B","R","V")}
    engine.generate([dict(prompt_token_ids=encode("Double three, please.",cfg["prompts"]["B"]))]*12,
                    SamplingParams(temperature=0,max_tokens=48,stop_token_ids=eos),use_tqdm=False)
    for rep,method in enumerate(design["order"]):
        path=dest/f"pass-{rep}.json"
        if path.exists():
            assert read(path)["method"]==method
            continue
        h={i:{} for i in ids}
        def emit(keys,k):
            if not keys: return
            prompts=[dict(prompt_token_ids=encoded[i,"B" if k=="S" else k]) for i in keys]
            params=greedy if k!="S" else [SamplingParams(temperature=.7,top_p=.95,n=3,max_tokens=512,
                    stop_token_ids=eos,seed=7510+int(i.split("-")[-1])) for i in keys]
            for i,out in zip(keys,engine.generate(prompts,params,use_tqdm=False),strict=True):
                for name,a in zip(SAMPLES if k=="S" else (k,),sorted(out.outputs,key=lambda o:o.index),strict=True):
                    h[i][name]=dict(reply=a.text,tokens=len(a.token_ids))
        torch.cuda.synchronize()
        start=perf_counter()
        emit(ids,"B")
        selected={i:"B" for i in ids}
        ordered=sorted(ids,key=lambda i:(num(h[i]["B"]["reply"]) is not None,-h[i]["B"]["tokens"],i))
        start_at=0
        left=48
        while start_at<len(ids):
            take=left//4 if method=="budget" else len(ids)
            if not take: break
            keys=ordered[start_at:start_at+take] if method=="budget" else ids
            start_at+=len(keys)
            emit(keys,"R")
            if method=="old":
                dispute=[i for i in keys if decide(h[i]["B"]["reply"],h[i]["R"]["reply"])[0] is None]
                emit(dispute,"V")
                for i in keys:
                    selected[i]=decide(h[i]["B"]["reply"],h[i]["R"]["reply"],h[i].get("V",{}).get("reply"))[0]
            else:
                dispute=[i for i in keys if num(h[i]["B"]["reply"]) is None or num(h[i]["B"]["reply"])!=num(h[i]["R"]["reply"])]
                emit(dispute,"S")
                for i in dispute:
                    selected[i]=winner({k:num(a["reply"]) for k,a in h[i].items()},FIVE,2)
                left-=len(keys)+3*len(dispute)
        torch.cuda.synchronize()
        seconds=perf_counter()-start
        calls=sum(len(v) for v in h.values())
        if method=="budget": assert calls<=144
        row=dict(method=method,seconds=seconds,completions=calls,output_tokens=sum(a["tokens"] for v in h.values() for a in v.values()),
                 selected=selected,rows=h)
        save(path,row)
        print(rep,method,round(seconds,3),calls,row["output_tokens"],flush=True)


if __name__=="__main__":
    main()
