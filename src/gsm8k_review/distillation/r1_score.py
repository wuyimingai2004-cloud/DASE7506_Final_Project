"""Read only the public final answer after any thinking block and score paired generations."""
import csv
import hashlib
import re
import sys
from collections import Counter
from fractions import Fraction

from ..analyze import write_csv
from ..verification.worksheet_score import compare, explicit_value
from .r1_study import ARMS, BUDGETS, PRIOR, ROOT, boxed_value, encode_lines, frozen, json_lines, manifest, public_rows, read, save


def final_part(text):
    if "</think>" in text:text=text.rsplit("</think>",1)[1]
    if "<think>" in text:return ""
    return text.strip()


def numeric(text):
    value=explicit_value(text.replace("−","-"))
    return value if value is not None else boxed_value(text)


def score_stage(stage,action,*,root=ROOT,sources=None,arm_pairs=None):
    sources=sources or {arm:(root,arm) for arm in ARMS}
    arms=tuple(sources)
    arm_pairs=arm_pairs or [("final_only","with_reasoning")]
    dest=root/"analysis"/stage
    dest.mkdir(parents=True,exist_ok=True)
    manual=dest/"decisions.jsonl"
    values={r["key"]:r["value"] for r in json_lines(manual)} if manual.exists() else {}
    old={}
    if action=="score":
        with (PRIOR/"analysis"/stage/"items.csv").open() as fh:
            old={r["item_id"]:r for r in csv.DictReader(fh)}
    public=public_rows() if stage=="held" else {}
    gradebook=[];queue={};totals={}
    def answer(q,txt):
        v=numeric(txt)
        if v is None and txt:
            k=hashlib.sha256((q+"\n"+txt).encode()).hexdigest()
            queue[k]=dict(key=k,question=q,reply=txt)
            if values.get(k) is not None:v=Fraction(values[k])
        return v
    for r in manifest(stage):
        ident,q=r["item_id"],r["question"]
        row=dict(item_id=ident)
        if action=="score":
            gold=Fraction(old[ident]["gold"])
            row.update(gold=str(gold),base=int(old[ident]["base"]),qwen_student=int(old[ident]["distilled"]))
        if stage=="held":
            pub=public.get(q.strip(),[])
            text=(pub[0].get("deepseek_r1_response") or "").strip() if len(pub)==1 else ""
            v=answer(q,text)
            row["r1_source_found"]=int(len(pub)==1)
            if action=="score":row.update(r1_teacher=int(v==gold),r1_value=str(v) if v is not None else "")
        for arm,(folder,stored_name) in sources.items():
            a=read(folder/f"outputs/{stage}/{ident}.{stored_name}.json")
            assert a["item_id"]==ident and a["arm"]==stored_name
            for budget in BUDGETS:
                key=f"{arm}_{budget}"
                txt=a["text"] if budget==max(BUDGETS) else a["prefix"]
                final=final_part(txt)
                truncated=a["output_tokens"]>budget or (a["output_tokens"]==budget and a["stop"]=="length")
                # At a cut in unstructured prose, score only an explicit final answer.
                if truncated and not re.search(r"final answer\s*:",final,re.I) and not re.search(r"\\boxed\{[^\n]+\}\s*[.\s$\\)\]]*$",final):
                    final=""
                v=answer(q,final)
                stat=totals.setdefault(key,Counter())
                stat.update(input_tokens=a["input_tokens"],output_tokens=min(budget,a["output_tokens"]),
                            budget_cut=int(truncated),no_final=int(not final),thinking_marker=int("<think>" in txt or "</think>" in txt))
                if action=="score":
                    row[key]=int(v==gold)
                    row[key+"_value"]=str(v) if v is not None else ""
        gradebook.append(row)
    frozen(dest/"format_queue.jsonl",encode_lines(queue[k] for k in sorted(queue)))
    if action=="queue":print(stage,"blind exceptions",len(queue));return
    assert set(values)==set(queue)
    keys=["base","qwen_student",*totals]
    if stage=="held":keys.append("r1_teacher")
    pairs=[(f"{a}_{k}",f"{b}_{k}") for a,b in arm_pairs for k in BUDGETS]
    pairs.extend(("base",f"{a}_{b}") for a in arms for b in BUDGETS)
    pairs.extend((f"{a}_512",f"{a}_1536") for a in arms)
    summary=dict(n=len(gradebook),scores={k:sum(r[k] for r in gradebook) for k in keys},
                 totals=totals,paired={a+"_to_"+b:compare(gradebook,a,b) for a,b in pairs},manual_records=len(queue))
    if stage=="held":summary["r1_teacher_exact_matches"]=sum(r["r1_source_found"] for r in gradebook)
    write_csv(dest/"items.csv",gradebook);save(dest/"summary.json",summary)
    print(stage,summary["scores"],flush=True)


if __name__=="__main__":
    for stage in ("held","svamp"):score_stage(stage,sys.argv[1])
