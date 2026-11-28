"""Fit identical Qwen LoRAs with full target supervision and bounded logit memory."""
import math
import random
import shutil
import sys
from time import perf_counter

from .r1_study import ARMS, LIMIT, MODEL, ROOT, full_ids, json_lines, read, save


def train(arm, *, root=ROOT, arms=ARMS, limit=LIMIT, targets=None):
    import peft
    import torch
    import torch.nn.functional as F
    import transformers
    from torch.utils.checkpoint import checkpoint

    assert arm in arms
    dest=root/"models"/arm
    if (dest/"training.json").exists():return
    cfg=read(root/"protocol.json")["lora"]
    transformers.set_seed(cfg["seed"])
    tk=transformers.AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rows=json_lines(targets or root/"targets.jsonl")
    examples=[full_ids(tk,r["question"],r[arm]) for r in rows]
    assert max(len(ids) for ids,_ in examples)<=limit
    raw=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={"":"cuda:0"},
                                                         attn_implementation="sdpa",local_files_only=True)
    raw.config.use_cache=False
    model=peft.get_peft_model(raw,peft.LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=0.,
             target_modules=cfg["target_modules"],bias="none",task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.train()
    core=model.get_base_model()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg["learning_rate"],weight_decay=0.)
    batch=cfg["microbatch"]*cfg["accumulation"]
    assert cfg["microbatch"]==1
    steps=cfg["epochs"]*math.ceil(len(rows)/batch)
    schedule=transformers.get_linear_schedule_with_warmup(optimizer,max(1,round(steps*cfg["warmup_fraction"])),steps)
    def chunk_loss(hidden, gold):
        return F.cross_entropy(core.lm_head(hidden).float(),gold,reduction="sum")
    losses=[];target_tokens=0;sequence_tokens=0
    torch.cuda.synchronize()
    start=perf_counter()
    for epoch in range(cfg["epochs"]):
        order=list(range(len(rows)));random.Random(cfg["seed"]+epoch).shuffle(order)
        for off in range(0,len(rows),batch):
            group=[examples[i] for i in order[off:off+batch]]
            group_tokens=sum(len(ids)-n for ids,n in group)
            optimizer.zero_grad(set_to_none=True)
            loss_sum=0.
            for ids,n in group:
                seq=torch.tensor(ids,device="cuda").unsqueeze(0)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    hidden=core.model(input_ids=seq,use_cache=False).last_hidden_state[0,n-1:-1]
                    labels=seq[0,n:]
                    loss=sum(checkpoint(chunk_loss,hidden[i:i+128],labels[i:i+128],use_reentrant=False)
                             for i in range(0,len(labels),128))
                if not torch.isfinite(loss).item():raise ValueError("Nonfinite training loss")
                (loss/group_tokens).backward()
                loss_sum+=loss.detach().item()
            torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step();schedule.step()
            losses.append(loss_sum/group_tokens)
            target_tokens+=group_tokens;sequence_tokens+=sum(len(ids) for ids,_ in group)
            if len(losses)%8==0:print(arm,len(losses),"/",steps,round(losses[-1],3),flush=True)
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    assert len(losses)==steps
    model.save_pretrained(dest/"adapter")
    merged=model.merge_and_unload(safe_merge=True)
    merged.config.use_cache=True
    merged.save_pretrained(dest/"merged",max_shard_size="4GB")
    for name in ("config.json","generation_config.json"):shutil.copy2(MODEL/name,dest/"merged"/name)
    save(dest/"training.json",dict(arm=arm,examples=len(rows),steps=steps,losses=losses,supervised_tokens=target_tokens,
         total_tokens=sequence_tokens,fit_seconds=elapsed,trainable=sum(p.numel() for p in params),
         gpu=torch.cuda.get_device_name(),peak_gib=torch.cuda.max_memory_allocated()/1024**3,
         torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__))
    print(arm,"trained",round(elapsed,2),"seconds",flush=True)


if __name__=="__main__":
    train(sys.argv[1])
