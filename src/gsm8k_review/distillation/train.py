"""Fit a completion-only LoRA adapter and export it for the existing inference environment."""
import math
import random
import shutil
import sys
from time import perf_counter

from .study import MODEL, ROOT, SETTINGS, STUDENT, json_lines, messages, read, save


def fit(arm):
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert arm in STUDENT
    cfg = SETTINGS
    dest = ROOT / "models" / arm
    if (dest / "training.json").exists():
        return
    start = perf_counter()
    transformers.set_seed(cfg["seed"])
    tk = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    def token_ids(chat, generation):
        text = tk.apply_chat_template(chat, tokenize=False, add_generation_prompt=generation)
        return tk.encode(text, add_special_tokens=False)
    rows = json_lines(ROOT / "targets.jsonl")
    encoded = []
    for row in rows:
        chat = messages(row["question"])
        prompt = token_ids(chat, True)
        full = token_ids(chat+[dict(role="assistant",content=row[arm])], False)
        assert full[:len(prompt)] == prompt and len(prompt)<len(full)<=cfg["max_length"], row["item_id"]
        encoded.append((full, len(prompt)))
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"":"cuda:0"},
                                                  attn_implementation="sdpa", local_files_only=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=0.,
                                            target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.train()
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.)
    batch = cfg["microbatch"]*cfg["accumulation"]
    steps = cfg["epochs"]*math.ceil(len(rows)/batch)
    sched = transformers.get_linear_schedule_with_warmup(opt, max(1, round(steps*cfg["warmup_fraction"])), steps)
    losses = []
    target_tokens = 0
    total_tokens = 0
    torch.cuda.synchronize()
    training_start = perf_counter()
    for epoch in range(cfg["epochs"]):
        order = list(range(len(rows)))
        random.Random(cfg["seed"]+epoch).shuffle(order)
        for offset in range(0,len(order),batch):
            group = [encoded[i] for i in order[offset:offset+batch]]
            count = sum(len(ids)-prompt_len for ids,prompt_len in group)
            group_loss = 0.
            opt.zero_grad(set_to_none=True)
            for i in range(0,len(group),cfg["microbatch"]):
                micro = group[i:i+cfg["microbatch"]]
                width = max(len(ids) for ids,_ in micro)
                ids = torch.full((len(micro),width), tk.pad_token_id, dtype=torch.long)
                mask = torch.zeros_like(ids)
                labels = torch.full_like(ids,-100)
                for j,(seq,prompt_len) in enumerate(micro):
                    ids[j,:len(seq)] = torch.tensor(seq)
                    mask[j,:len(seq)] = 1
                    labels[j,prompt_len:len(seq)] = ids[j,prompt_len:len(seq)]
                n = sum(len(seq)-pref for seq,pref in micro)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda(), use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                (loss*(n/count)).backward()
                group_loss += loss.detach().item()*n/count
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            sched.step()
            losses.append(group_loss)
            target_tokens += count
            total_tokens += sum(len(ids) for ids,_ in group)
            if len(losses)%8 == 0:
                print(arm, len(losses), "/", steps, "loss",round(group_loss,3),flush=True)
    torch.cuda.synchronize()
    fit_seconds = perf_counter()-training_start
    assert len(losses) == steps
    model.save_pretrained(dest/"adapter")
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    merged.save_pretrained(dest/"merged", max_shard_size="4GB")
    # Keep the known architecture configuration understood by the vLLM environment.
    for filename in ("config.json","generation_config.json"):
        shutil.copy2(MODEL/filename, dest/"merged"/filename)
    save(dest/"training.json",dict(arm=arm, examples=len(rows), steps=steps, losses=losses,
         supervised_tokens=target_tokens, input_and_target_tokens=total_tokens, trainable=sum(p.numel() for p in params),
         torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
         gpu=torch.cuda.get_device_name(), peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
         fit_seconds=fit_seconds, total_seconds=perf_counter()-start))
    print(arm, "saved", round(fit_seconds,1), "fit seconds",flush=True)


if __name__=="__main__":
    fit(sys.argv[1])
