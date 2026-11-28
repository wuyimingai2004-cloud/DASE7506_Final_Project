"""Collect blinded, tool-free Astra teacher solutions with item and usage accounting."""
import argparse
import concurrent.futures
import hashlib
import os
import json
import random
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from .study import ROOT as PRIOR, encode_lines, frozen, json_lines, manifest, read, save

ROOT = Path("experiments/astra_distillation")
MODEL = "gpt-6.2-astra"
EFFORT = "medium"
SIZE = 12
SEED = 7527
STAGES = ("train", "held", "svamp")
PROMPT = """Solve each independent math word problem from its wording. Write a concise teaching solution for a student: identify the requested quantity and show the essential numerical steps with units in clear English. Use a few short sentences as needed. No tools or reference answers. If the wording is inconsistent, answer the literal question using the most reasonable interpretation. Return a JSON object with exactly one solutions array in input order. Each entry has three string fields: id, work (your concise worked solution), answer (a number only, e.g. 125, 1.5 or 3/4). No Markdown fence. Problems:\n"""


def prepare():
    training = [dict(item_id=r["item_id"], question=r["question"]) for r in json_lines(PRIOR/"targets.jsonl")]
    assert len(training)==483
    for stage in STAGES:
        rows = training if stage=="train" else random.Random(SEED+(stage=="svamp")).sample(manifest(stage),96)
        frozen(ROOT/f"questions/{stage}.jsonl", encode_lines(rows))
    cfg = dict(model=MODEL, effort=EFFORT, seed=SEED, batch=SIZE, prompt=PROMPT, teacher_counts=[483,96,96],
               controls="Exact same train IDs for both students: use earlier Qwen targets on intersection of Astra numerical successes. Retrain matched control whenever this intersection is smaller than 483.",
               primary="Qwen student on all 384 held GSM8K. SVAMP 1000 historical secondary. Teacher comparisons on fixed 96 per set, not full-set estimates.",
               retries="Retry transport, schema or tool-use failures only. Never retry an incorrect number. No reference or feedback to teacher.",
               config="Same student base, prompt, seed, optimizer, rank, epochs and max output as previous study. One run.")
    frozen(ROOT/"protocol.json",(json.dumps(cfg,indent=2)+"\n").encode())


def rows_for(stage):
    return json_lines(ROOT/f"questions/{stage}.jsonl")


def read_solutions(text, batch):
    text=text.strip()
    if text.startswith("```"):
        text=text.split("\n",1)[1].rsplit("```",1)[0].strip()
    rows=json.loads(text)["solutions"]
    if [r["id"] for r in rows] != [r["item_id"] for r in batch]:
        raise ValueError("teacher output IDs or order changed")
    for r in rows:
        if not isinstance(r["work"],str) or not r["work"].strip():
            raise ValueError("missing worked solution")
        if not isinstance(r["answer"],str):
            raise ValueError("answer must use a numeric string")
        Fraction(r["answer"].replace(",","").strip())
    return rows


def batch_jobs(stage):
    rows=rows_for(stage)
    return [(stage,i//SIZE,rows[i:i+SIZE]) for i in range(0,len(rows),SIZE)]


def collect(job, *, root=ROOT, request=None, parse=read_solutions):
    stage, index, batch = job
    folder = root/"batches"/stage
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/f"{index:03}.json"
    if request is None:
        request = PROMPT+json.dumps([dict(id=r["item_id"],question=r["question"]) for r in batch],ensure_ascii=False)
    digest = hashlib.sha256(request.encode()).hexdigest()
    if dest.exists():
        old=read(dest)
        assert old["prompt_sha256"]==digest and old["model"]==MODEL
        return
    command = [os.environ.get("CODEX_CLI", "codex"),"exec","--skip-git-repo-check","--ignore-user-config",
               "-s","read-only","--disable","shell_tool","--disable","unified_exec","--disable","multi_agent",
               "-c",'web_search="disabled"',"-m",MODEL,"-c",f'model_reasoning_effort="{EFFORT}"',"--json"]
    attempts = sorted(folder.glob(f"{index:03}.attempt-*.json"))
    for attempt in range(len(attempts)+1,len(attempts)+3):
        with tempfile.TemporaryDirectory(prefix="dase7506-teacher-") as tmp:
            started=time.perf_counter()
            proc=subprocess.run(command+["-C",tmp,"-"],input=request,text=True,capture_output=True,timeout=360)
            seconds=time.perf_counter()-started
        events=[]
        for line in proc.stdout.splitlines():
            try: events.append(json.loads(line))
            except ValueError: pass
        completed = [e for e in events if e.get("type")=="turn.completed"]
        items = [e["item"] for e in events if e.get("type")=="item.completed"]
        answers = [x.get("text","") for x in items if x["type"]=="agent_message"]
        thread = next((e["thread_id"] for e in events if e.get("type")=="thread.started"),None)
        warnings = [e.get("message", e.get("error")) for e in events if e.get("type") in ("error","turn.failed")]
        meta=dict(model=MODEL,effort=EFFORT,thread=thread,seconds=seconds,returncode=proc.returncode,
                  usage=completed[-1].get("usage",{}) if completed else {},item_types=[x["type"] for x in items],
                  prompt_sha256=digest,attempt=attempt)
        try:
            if proc.returncode or not thread or len(completed)!=1 or not answers or any(x["type"] not in ("agent_message","reasoning") for x in items):
                raise ValueError("incomplete or tool-using teacher turn")
            solutions=parse(answers[-1],batch)
        except (KeyError,ValueError,TypeError,ZeroDivisionError) as exc:
            save(folder/f"{index:03}.attempt-{attempt}.json",dict(**meta,errors=warnings,error=str(exc)))
            print(stage,index,"failed",str(exc),str(warnings)[-450:],flush=True)
            if any(s in str(warnings).lower() for s in ("limit","quota","unauthorized","not supported","expired")):
                raise RuntimeError("teacher endpoint unavailable") from exc
            continue
        save(dest,dict(**meta,solutions=solutions))
        print(stage,index,len(solutions),meta["usage"],flush=True)
        return
    raise RuntimeError(f"teacher batch failed: {stage}/{index}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","pilot","collect"])
    args=parser.parse_args()
    if args.action=="prepare":prepare();return
    if args.action=="pilot":collect(batch_jobs("train")[0]);return
    assert (ROOT/"batches/train/000.json").exists()
    jobs=[job for stage in ("held","svamp","train") for job in batch_jobs(stage)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        # At most two outstanding calls. Stop issuing calls on service or quota errors.
        pending=set()
        for job in jobs:
            if len(pending)==2:
                done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:future.result()
            pending.add(pool.submit(collect,job))
        for future in pending:future.result()


if __name__=="__main__":
    main()
