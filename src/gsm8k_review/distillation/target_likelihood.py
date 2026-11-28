"""Measure how likely both sets of worked answers are under the original Qwen model."""
from .astra_study import ARMS, ROOT, json_lines, save, view
from .study import MODEL, messages


def measure():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={"":"cuda:0"},
                                                attn_implementation="sdpa",local_files_only=True)
    model.eval()
    results={}
    by_id={}
    with torch.inference_mode():
        for arm in ARMS:
            rows=json_lines(view(arm)/"targets.jsonl")
            total_tokens=0
            total_nll=0.
            per_question=[]
            for offset in range(0,len(rows),2):
                group=rows[offset:offset+2]
                encoded=[]
                for r in group:
                    msg=messages(r["question"])
                    pref=tk.encode(tk.apply_chat_template(msg,tokenize=False,add_generation_prompt=True),add_special_tokens=False)
                    full=tk.encode(tk.apply_chat_template(msg+[dict(role="assistant",content=r["distilled"])],tokenize=False,add_generation_prompt=False),add_special_tokens=False)
                    assert full[:len(pref)]==pref
                    encoded.append((full,len(pref)))
                width=max(len(seq) for seq,_ in encoded)
                ids=torch.full((len(group),width),tk.pad_token_id,dtype=torch.long,device="cuda")
                labels=torch.full_like(ids,-100)
                mask=torch.zeros_like(ids)
                for i,(seq,n) in enumerate(encoded):
                    ids[i,:len(seq)]=torch.tensor(seq,device="cuda")
                    mask[i,:len(seq)]=1
                    labels[i,n:len(seq)]=ids[i,n:len(seq)]
                logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                target=labels[:,1:].contiguous()
                losses=F.cross_entropy(logits[:,:-1].float().transpose(1,2),target,reduction="none",ignore_index=-100)
                for r,l,n in zip(group,losses.sum(dim=1).tolist(),target.ne(-100).sum(dim=1).tolist()):
                    assert n>0
                    by_id.setdefault(r["item_id"],{})[arm]=dict(tokens=n,nll_sum=l)
                    per_question.append(l/n);total_tokens+=n;total_nll+=l
            results[arm]=dict(questions=len(rows),tokens=total_tokens,token_weighted_nll=total_nll/total_tokens,
                              mean_question_nll=sum(per_question)/len(per_question))
            print(arm,results[arm],flush=True)
    assert all(set(v)==set(ARMS) for v in by_id.values()) and len(by_id)==480
    results["astra_higher_nll_questions"]=sum(
        v["astra"]["nll_sum"]/v["astra"]["tokens"]>v["matched_qwen"]["nll_sum"]/v["matched_qwen"]["tokens"]
        for v in by_id.values())
    save(ROOT/"analysis/target_likelihood_items.json",by_id)
    save(ROOT/"analysis/target_likelihood.json",results)


if __name__=="__main__":
    measure()
