"""Run the original strategies and the evidence-gated review on a frozen manifest."""
import argparse
import fcntl
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from ..run import sha, write_response
from .policy import adjudication_messages, needs_judge, select

ROOT = Path("experiments/evidence_review")


def messages_for(cond, question, system, prompts, history):
    first = [{"role":"system","content":system},
             {"role":"user","content":question+"\n\n"+prompts["R" if cond=="R" else "B"]}]
    if cond in ("B","R"):
        return first
    b = history["B"]["reply"]
    if cond == "C":
        return first + [{"role":"assistant","content":b},{"role":"user","content":prompts["C"]}]
    candidate = history["R"]["reply"]
    if needs_judge(b,candidate):
        return adjudication_messages(system,question,b)
    return None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["dev","holdout"])
    ap.add_argument("--model",type=Path,required=True)
    a=ap.parse_args()
    dest=ROOT/"runs"/a.stage
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads((ROOT/"protocol.json").read_text())
    manifest=ROOT/f"manifests/{a.stage}.jsonl"
    assert sha(manifest.read_bytes())==cfg["sha256"][a.stage]
    assert sha(Path(__file__).with_name("policy.py").read_bytes())==cfg["sha256"]["policy.py"]
    prompts={}
    for c in "BCRJ":
        f=ROOT/f"prompts/{c}.txt"
        assert sha(f.read_bytes())==cfg["sha256"][c]
        prompts[c]=f.read_text()
    items=[json.loads(l) for l in manifest.read_text().splitlines()]
    model=LLM(model=str(a.model),dtype="bfloat16",max_model_len=4096,max_num_seqs=10,
              kv_cache_memory_bytes=1536*1024**2,enforce_eager=True,seed=7506,generation_config="vllm",
              gpu_memory_utilization=0.30)
    tk=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    stop=json.loads((a.model/"generation_config.json").read_text())["eos_token_id"]
    params=SamplingParams(temperature=0,max_tokens=512,stop_token_ids=stop)
    env=dict(vllm=vllm.__version__,torch=torch.__version__,device=torch.cuda.get_device_name(),
             python=platform.python_version(),temperature=0,max_tokens=512,stop_ids=stop,
             max_num_seqs=10,template_hash=sha(tk.chat_template.encode()),kv_cache_bytes=1536*1024**2,
             dtype="bfloat16",revision=cfg["model_revision"],runner_hash=sha(Path(__file__).read_bytes()))
    envfile=ROOT/"inference.json"
    if envfile.exists() and json.loads(envfile.read_text())!=env:
        raise ValueError("Inference settings changed")
    envfile.write_text(json.dumps(env,indent=2)+"\n")
    run_id=sha(envfile.read_bytes()+(ROOT/"protocol.json").read_bytes()+manifest.read_bytes())[:16]
    for offset in range(0,len(items),10):
        group=items[offset:offset+10]
        history={item["item_id"]:{} for item in group}
        for cond in ["B","C","R","J"]:
            pending=[]
            token_inputs=[]
            for item in group:
                i=item["item_id"]
                msgs=messages_for(cond,item["question"],cfg["system"],prompts,history[i])
                path=dest/f"{i}.{cond}.json"
                if msgs is None:
                    if path.exists():
                        raise ValueError(f"Unexpected judgment: {path}")
                    continue
                if path.exists():
                    old=json.loads(path.read_text())
                    assert old["messages"]==msgs and old["run_id"]==run_id
                    history[i][cond]=old
                    continue
                ids=tk.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
                assert len(ids)+512<=4096
                token_inputs.append({"prompt_token_ids":ids})
                pending.append((i,path,msgs))
            if not pending:
                continue
            start=datetime.now(timezone.utc).isoformat()
            t=time.perf_counter()
            outs=model.generate(token_inputs,params,use_tqdm=False)
            seconds=time.perf_counter()-t
            for (i,path,msgs),tokens,out in zip(pending,token_inputs,outs,strict=True):
                assert list(out.prompt_token_ids)==tokens["prompt_token_ids"]
                g=out.outputs[0]
                row=dict(item_id=i,condition=cond,messages=msgs,run_id=run_id,reply=g.text,stop=g.finish_reason,
                         started=start,batch_id=f"{a.stage}-{offset}-{cond}",batch_n=len(pending),batch_seconds=seconds,
                         input_tokens=len(out.prompt_token_ids),output_tokens=len(g.token_ids))
                write_response(path,row)
                history[i][cond]=row
        for i,h in history.items():
            source,why=select(h["B"]["reply"],h["R"]["reply"],h["J"]["reply"] if "J" in h else None)
            row=dict(item_id=i,source=source,reason=why,reply=h[source]["reply"],run_id=run_id,
                     reply_hashes={c:sha(v["reply"].encode()) for c,v in h.items()})
            write_response(dest/f"{i}.D.json",row)
        print(a.stage,offset+len(group),"/",len(items),flush=True)


if __name__=="__main__":
    main()
