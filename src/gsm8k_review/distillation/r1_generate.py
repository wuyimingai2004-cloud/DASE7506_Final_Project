"""Collect a single deterministic answer per student and replay its two output budgets."""
import sys
from time import perf_counter

from .r1_study import ARMS, BUDGETS, MODEL, ROOT, manifest, messages, read, save


def generate(arm, *, root=ROOT, arms=ARMS):
    import torch, vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    assert arm in arms
    model=root/"models"/arm/"merged"
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    cap=max(BUDGETS);lower=min(BUDGETS)
    start=perf_counter()
    engine=LLM(model=str(model.resolve()),tokenizer=str(MODEL),dtype="bfloat16",max_model_len=4096,
               max_num_seqs=40,max_num_batched_tokens=1536,kv_cache_memory_bytes=1024**3,
               enforce_eager=True,seed=7506,generation_config="vllm",gpu_memory_utilization=.20)
    save(root/f"runtime/{arm}.json",dict(load_seconds=perf_counter()-start,torch=torch.__version__,
         vllm=vllm.__version__,gpu=torch.cuda.get_device_name(),max_tokens=cap))
    opt=SamplingParams(temperature=0,max_tokens=cap,stop_token_ids=read(MODEL/"generation_config.json")["eos_token_id"])
    for stage in ("held","svamp"):
        rows=manifest(stage)
        for off in range(0,len(rows),48):
            jobs=[];prompts=[]
            for r in rows[off:off+48]:
                path=root/"outputs"/stage/f"{r['item_id']}.{arm}.json"
                if path.exists():continue
                ids=tk.apply_chat_template(messages(r["question"]),tokenize=True,add_generation_prompt=True)
                assert len(ids)+cap<=4096
                jobs.append((path,r["item_id"]))
                prompts.append(dict(prompt_token_ids=ids))
            if not jobs:continue
            start=perf_counter();outs=engine.generate(prompts,opt,use_tqdm=False);seconds=perf_counter()-start
            for (path,ident),out in zip(jobs,outs,strict=True):
                reply=out.outputs[0]
                size=len(reply.token_ids)
                prefix=reply.text if size<=lower else tk.decode(reply.token_ids[:lower],skip_special_tokens=True,
                                                                  clean_up_tokenization_spaces=False)
                save(path,dict(item_id=ident,arm=arm,input_tokens=len(out.prompt_token_ids),output_tokens=size,
                     text=reply.text,prefix=prefix,stop=reply.finish_reason,seconds_share=seconds/len(jobs)))
            print(arm,stage,min(off+48,len(rows)),len(rows),flush=True)


if __name__=="__main__":
    generate(sys.argv[1])
