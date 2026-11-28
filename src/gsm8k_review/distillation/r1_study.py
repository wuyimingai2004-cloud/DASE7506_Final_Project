"""Match English GSM8K records and build final-only versus full R1 reasoning targets."""
import json
import os
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from .r1_source import ROOT as SOURCE_ROOT, REV, SHA, digest
from .study import MODEL, ROOT as PRIOR, SETTINGS, encode_lines, frozen, json_lines, manifest, messages, read, save

ARMS=("final_only","with_reasoning")
LIMIT=int(os.environ.get("R1_TRAIN_CONTEXT","1536"))
if LIMIT not in (1536,3072):
    raise ValueError("Supported full training context sizes are 1536 and 3072")
ROOT=SOURCE_ROOT if LIMIT==1536 else SOURCE_ROOT.with_name(f"r1_distillation_{LIMIT}")
BUDGETS=(512,1536)
CANDIDATES=Path("experiments/astra_distillation/students/astra/experiments/solver_distillation/targets.jsonl")


def boxed_value(text):
    starts=list(re.finditer(r"\\boxed\s*\{",text))
    if not starts:return None
    start=starts[-1].end()
    level=1
    for i in range(start,len(text)):
        level+=(text[i]=="{")-(text[i]=="}")
        if level==0:break
    if level:return None
    value=text[start:i].strip().replace("−","-").replace("$","").replace(r"\,", "").replace(r"\!", "")
    value=re.sub(r"\\(?:text|mathrm)\s*\{([^{}]*)\}",r"\1",value).strip()
    value=value.replace(r"\%","%").replace(r"\ "," ")
    value=re.sub(r"^\\(?:d?frac|tfrac)\{(-?[\d,]+)\}\{([\d,]+)\}",r"\1/\2",value)
    m=re.fullmatch(r"\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?)(?:\s*(?:%|[A-Za-z]+(?:\s+[A-Za-z]+){0,3}))?\s*\.?",value)
    if not m:return None
    try:return Fraction(m[1].replace(",",""))
    except (ValueError,ZeroDivisionError):return None


def public_rows():
    path=SOURCE_ROOT/"source/train.jsonl"
    assert digest(path)==SHA
    lookup=defaultdict(list)
    with path.open() as fh:
        for line in fh:
            r=json.loads(line)
            assert r["split"]=="train"
            lookup[r["question"].strip()].append(r)
    return lookup


def full_ids(tk,question,answer):
    msg=messages(question)
    def encode(chat,prompt):
        return tk.encode(tk.apply_chat_template(chat,tokenize=False,add_generation_prompt=prompt),add_special_tokens=False)
    prefix=encode(msg,True)
    full=encode(msg+[dict(role="assistant",content=answer)],False)
    assert full[:len(prefix)]==prefix and len(full)>len(prefix)
    return full,len(prefix)


def prepare():
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    old=json_lines(CANDIDATES)
    assert len(old)==480
    public=public_rows()
    refs={r["item_id"]:Fraction(r["gold"]) for r in json_lines(PRIOR/"refs/train.jsonl")}
    stages={s:manifest(s) for s in ("held","svamp")}
    seen={r["question"].strip() for rows in stages.values() for r in rows}
    counts=Counter();targets=[];audit=[]
    for row in old:
        ident,q=row["item_id"],row["question"]
        assert q.strip() not in seen
        records=public.get(q.strip(),[])
        verdict="missing_or_duplicate"
        info=dict(item_id=ident,matches=len(records))
        if len(records)==1:
            counts["exact_unique_match"]+=1
            r=records[0]
            reason=(r.get("deepseek_r1_reasoning") or "").strip()
            final=(r.get("deepseek_r1_response") or "").strip()
            value=boxed_value(final)
            if value is None:verdict="unreadable_teacher_number"
            elif value!=refs[ident]:verdict="teacher_gold_mismatch"
            elif not reason.startswith("<think>") or not reason.endswith("</think>") or reason.count("</think>")!=1 or not reason[7:-8].strip() or not final:
                verdict="incomplete_text"
            else:
                final=final+"\n\nFinal answer: "+str(value)
                trace=reason+"\n\n"+final
                ids,n=full_ids(tk,q,trace)
                fin,pref=full_ids(tk,q,final)
                assert n==pref
                info.update(trace_sequence=len(ids),trace_target=len(ids)-n,final_target=len(fin)-pref)
                if len(ids)>LIMIT:verdict="exceeds_full_context"
                else:
                    verdict="retained";targets.append(dict(item_id=ident,question=q,final_only=final,with_reasoning=trace))
        info["status"]=verdict
        counts[verdict]+=1
        audit.append(info)
    assert targets and len({r["item_id"] for r in targets})==len(targets)
    frozen(ROOT/"targets.jsonl",encode_lines(targets))
    frozen(ROOT/"selection.jsonl",encode_lines(audit))
    prior=read(PRIOR/"protocol.json")
    cfg=dict(revision=REV,sha256=SHA,teacher="DeepSeek-R1-671B, PaddlePaddle WINT4 English release",
             reference_pool=480,match="exact English question after stripping outer whitespace",counts=counts,
             model_revision=prior["model_revision"],arms=ARMS,budgets=BUDGETS,train_context_limit=LIMIT,
             lora={**SETTINGS,"max_length":LIMIT,"microbatch":1,"accumulation":16},rule="Same questions and identical final explanation, differing only by full public <think> block. No truncation of targets. No gold fed to generation.",
             evaluation="All 384 held GSM8K and 1000 historical SVAMP. Generate up to 1536 once; score the 512-token prefix separately with the same numerical reader. Open thinking block at budget limit counts as missing final.",
             selection=f"Retain complete, gold-correct, unambiguously boxed English solutions whose full target and prompt fit {LIMIT}. Compare paired numeric exact match; no model selection.")
    frozen(ROOT/"protocol.json",(json.dumps(cfg,indent=2)+"\n").encode())
    print("R1 cohort",dict(counts),flush=True)


if __name__=="__main__":prepare()
