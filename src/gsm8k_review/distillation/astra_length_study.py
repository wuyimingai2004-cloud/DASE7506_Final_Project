"""Fit and grade students on two fixed cohorts with the R1 training and scoring harness."""
import argparse
import csv
import json
import os
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .astra_detailed_teacher import ARMS, R1, ROOT
from .r1_source import digest
from .r1_study import BUDGETS, PRIOR, encode_lines, frozen, json_lines, manifest, read, save
from ..verification.worksheet_score import compare

COHORTS = ("all480","matched467")
PAIRS = (("deepseek","detailed"),("short","detailed"))


def controls():
    all_rows = json_lines(ROOT/"controls.jsonl")
    for cohort in COHORTS:
        folder = ROOT/cohort
        rows = [r for r in all_rows if cohort=="all480" or r["subset"]]
        count = 480 if cohort=="all480" else 467
        assert len(rows)==count and len({r["item_id"] for r in rows})==count
        for stage in ("held","svamp"):
            assert {r["question"].strip() for r in rows}.isdisjoint(r["question"].strip() for r in manifest(stage))
        data = [{k:r[k] for k in ("item_id","question","short","deepseek")} for r in rows]
        frozen(folder/"control_targets.jsonl", encode_lines(data))
        cfg = dict(lora=read(R1/"protocol.json")["lora"], arms=ARMS, budgets=BUDGETS,
                   cohort=cohort, train_context_limit=3072, num_questions=count,
                   controls_sha256=digest(folder/"control_targets.jsonl"), selection="All answers in this cohort, numerical accuracy never used for further filtering.")
        frozen(folder/"protocol.json", (json.dumps(cfg,indent=2)+"\n").encode())


def sources(cohort):
    result={arm:(ROOT/cohort,arm) for arm in ARMS}
    if cohort=="matched467":
        result["deepseek"]=(R1,"final_only")
    return result


def provenance():
    selected=[read(p) for p in (ROOT/"batches").glob("*/*.json") if ".attempt-" not in p.name]
    failed=[read(p) for p in (ROOT/"batches").glob("*/*.attempt-*.json")]
    wanted={r["thread"] for r in selected}
    assert len(wanted)==len(selected)
    traces={}
    for p in Path(os.environ["ASTRA_SESSION_DIR"]).glob("*/*/*/rollout-*.jsonl"):
        ident=p.stem[-36:]
        if ident not in wanted: continue
        with p.open() as f:
            contexts=[a["payload"] for a in map(json.loads,f) if a["type"]=="turn_context"]
        assert contexts and all(x["model"]=="gpt-6.2-astra" and x["effort"]=="medium" for x in contexts)
        traces[ident]=dict(model="gpt-6.2-astra",effort="medium")
    assert set(traces)==wanted
    usage=Counter()
    for r in selected+failed: usage.update(r["usage"])
    assert all(set(r["item_types"])<={"agent_message","reasoning"} for r in selected)
    return dict(sessions=traces,successful_calls=len(selected),format_or_transport_failures=len(failed),
                recorded_usage=usage,summed_call_seconds=sum(r["seconds"] for r in selected+failed))


def summarize():
    import math
    from safetensors import safe_open
    teachers=json_lines(ROOT/"teacher_audit.jsonl")
    assert len(teachers)==480
    output=dict(teachers={},paired_cohorts={},training={},provenance=provenance())
    data={}
    for cohort in COHORTS:
        folder=ROOT/cohort
        rows=[r for r in teachers if cohort=="all480" or r["subset"]]
        ctrl=json_lines(folder/"control_targets.jsonl")
        all_rows=json_lines(folder/"targets.jsonl")
        assert len(rows)==len(ctrl)==len(all_rows)
        assert all(all(x[k]==y[k] for k in x) for x,y in zip(ctrl,all_rows,strict=True))
        assert [r["item_id"] for r in all_rows]==[r["item_id"] for r in rows]
        n=len(rows)
        astra=sum(r["actual"] for r in rows)
        deep=sum(r["target"] for r in rows)
        output["teachers"][cohort]=dict(n=n,astra_mean=astra/n,deepseek_mean=deep/n,
            ratio=astra/deep,within_15_percent=sum(abs(r["actual"]-r["target"])<=.15*r["target"] for r in rows),
            mean_abs_error=statistics.mean(abs(r["actual"]-r["target"]) for r in rows),
            used_revision=sum(r["stage"]=="length" for r in rows),
            correct={k:sum(Fraction(r[k])==Fraction(r["gold"]) for r in rows) for k in ("first_value","astra_value","deepseek_value")})
        output["training"][cohort]={}
        for arm,(root,key) in sources(cohort).items():
            meta=read(root/f"models/{key}/training.json")
            assert meta["steps"]==60 and meta["examples"]==n and all(math.isfinite(v) for v in meta["losses"])
            with safe_open(str(root/f"models/{key}/adapter/adapter_model.safetensors"),framework="pt",device="cpu") as f:
                names=[k for k in f.keys() if ".lora_B." in k]
                assert len(names)==72
                for k in names:
                    t=f.get_tensor(k)
                    assert t.isfinite().all() and t.count_nonzero().item()>0
            if arm in ("deepseek","detailed"):assert meta["supervised_tokens"]==2*(deep if arm=="deepseek" else astra)
            output["training"][cohort][arm]={k:v for k,v in meta.items() if k!="losses"}
        for stage in ("held","svamp"):
            dest=folder/"analysis"/stage
            with (dest/"items.csv").open() as f:
                scored={r["item_id"]:r for r in csv.DictReader(f)}
            assert len(scored)==(384 if stage=="held" else 1000)
            sums=read(dest/"summary.json")
            for arm,(root,key) in sources(cohort).items():
                total=Counter()
                for ident,r in scored.items():
                    a=read(root/f"outputs/{stage}/{ident}.{key}.json")
                    assert a["arm"]==key and a["item_id"]==ident
                    for cap in BUDGETS:
                        column=f"{arm}_{cap}"
                        val=r[column+"_value"]
                        correct=bool(val) and Fraction(val)==Fraction(r["gold"])
                        assert int(r[column])==int(correct)
                        total[column]+=int(correct)
                        total[cap]+=min(a["output_tokens"],cap)
                for cap in BUDGETS:
                    column=f"{arm}_{cap}"
                    assert total[column]==sums["scores"][column]
                    assert total[cap]==sums["totals"][column]["output_tokens"]
            data[cohort,stage]=scored
    for stage in ("held","svamp"):
        small,large=data["matched467",stage],data["all480",stage]
        assert small.keys()==large.keys()
        for arm in ARMS:
            for cap in BUDGETS:
                k=f"{arm}_{cap}"
                pairs=[dict(small=int(small[i][k]),large=int(large[i][k])) for i in small]
                output["paired_cohorts"][f"{stage}_{k}"]=compare(pairs,"small","large")
    save(ROOT/"comparison.json",output)
    print("Verified cohorts, adapters, item scores, cost totals and successful teacher sessions.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("controls","train","generate","queue","score","summarize"))
    p.add_argument("cohort",choices=COHORTS,nargs="?")
    p.add_argument("arm",choices=ARMS,nargs="?")
    args=p.parse_args()
    if args.action=="controls":controls()
    elif args.action=="summarize":summarize()
    elif args.action in ("train","generate"):
        from .r1_train import train
        from .r1_generate import generate
        root,arm=sources(args.cohort)[args.arm]
        if root==R1:print("Reusing exact frozen 467-question DeepSeek control.")
        elif args.action=="train":
            train(arm,root=root,arms=ARMS,limit=3072,targets=root/("targets.jsonl" if arm=="detailed" else "control_targets.jsonl"))
        else:generate(arm,root=root,arms=ARMS)
    else:
        from .r1_score import score_stage
        for stage in ("held","svamp"):
            score_stage(stage,args.action,root=ROOT/args.cohort,sources=sources(args.cohort),arm_pairs=PAIRS)
