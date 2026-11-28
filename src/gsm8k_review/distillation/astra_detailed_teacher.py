"""Collect independent student-facing Astra solutions matched to R1 final-answer lengths."""
import argparse
import concurrent.futures
import itertools
import json
from fractions import Fraction
from pathlib import Path

from .astra_teacher import collect, read_solutions
from .r1_source import digest
from .r1_study import CANDIDATES, MODEL, PRIOR, boxed_value, full_ids, public_rows
from .study import encode_lines, frozen, json_lines, read

ROOT = Path("experiments/astra_length_matched")
R1 = Path("experiments/r1_distillation_3072")
ARMS = ("short", "detailed", "deepseek")
SIZE = 10
PROMPT = """Independently solve each English math problem. Teach a student how to obtain the requested quantity. Make quantities, units, intermediate results, and equations explicit. Return only a JSON object with a solutions array in input order. Each entry has id, work, notes, answer. Work is a complete standalone worked solution in natural paragraphs with every necessary step and conclusion. Notes is a list of exactly three distinct optional short standalone student-facing sentences: a units/quantity explanation, a verification, or an alternative check. Any selection of notes must make sense immediately after work. Do not change or qualify the answer in notes. Answer is a numeric string, with no unit, comma, or currency symbol. Use readable English and mathematical notation where helpful. No tools. Each item has a desired total token length including a short final answer line in Qwen's tokenizer. Aim for work with approximately 75–85 percent of its target token count; each optional note should contribute roughly 10–15 percent. Use no padding, restatement of the full question, or invented assumptions. Problems:\n"""


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def prepare():
    tk = tokenizer()
    old = json_lines(CANDIDATES)
    sub = {r["item_id"]: r for r in json_lines(R1 / "targets.jsonl")}
    public = public_rows()
    entries = []
    controls = []
    for row in old:
        ident, q = row["item_id"], row["question"]
        record, = public[q.strip()]
        work = record["deepseek_r1_response"].strip()
        value = boxed_value(work)
        assert value is not None
        reply = work + "\n\nFinal answer: " + str(value)
        ids, offset = full_ids(tk, q, reply)
        assert len(ids) <= 3072
        if ident in sub:
            assert sub[ident]["final_only"] == reply
        entries.append(dict(item_id=ident, question=q, target_tokens=len(ids)-offset))
        controls.append(dict(item_id=ident, question=q, short=row["distilled"], deepseek=reply,
                             deepseek_answer=str(value), subset=ident in sub))
    assert len(old) == len({r["item_id"] for r in entries}) == 480 and len(sub) == 467
    frozen(ROOT/"questions.jsonl", encode_lines(entries))
    frozen(ROOT/"controls.jsonl", encode_lines(controls))
    cfg = dict(prompt=PROMPT, primary=480, subset=467, batch=SIZE, model="gpt-6.2-astra", effort="medium",
               attempts="Initial pass from question and length only. One length-only revision for items farther than max(12 tokens, 15%) from target. No answer-accuracy-based regeneration or filtering.",
               selection="Choose nearest length among complete eligible combinations of mandatory work and complete optional sentences. Ties prefer first pass and fewer optional sentences. No gold or R1 wording seen by teacher.",
               criterion="Aggregate mean within 5% of R1, report individual discrepancies. No truncation, padding, or exclusion.",
               primary_outcome="Paired exact match on 384 GSM8K at 512 generated tokens. Also report 1536 budget and all 1000 historical SVAMP questions at both budgets.",
               reference_lora=read(R1/"protocol.json")["lora"], reference_protocol_sha256=digest(R1/"protocol.json"),
               controls="All 480 train IDs regardless of each teacher's numerical correctness. The 467 subset was previously filtered on R1. The short teacher outputs were previously filtered on correctness in all 480.")
    frozen(ROOT/"protocol.json", (json.dumps(cfg, indent=2)+"\n").encode())
    print("prepared", len(entries), len(sub), flush=True)


def parse(text, batch):
    rows = read_solutions(text, batch)
    for row in rows:
        notes = row.get("notes")
        if not isinstance(notes, list) or len(notes) != 3 or not all(isinstance(s,str) and s.strip() for s in notes):
            raise ValueError("invalid optional teaching sentences")
    return rows


def job(stage, index, batch):
    payload = [dict(id=r["item_id"], question=r["question"], target_tokens=r["target_tokens"]) for r in batch]
    intro = PROMPT
    if stage == "length":
        for item, row in zip(payload, batch):
            item["length_feedback"] = row["feedback"]
        intro += "Your previous visible answer missed the target length. Use the length feedback to adjust the amount of detail.\n"
    collect((stage,index,batch), root=ROOT, request=intro+json.dumps(payload,ensure_ascii=False), parse=parse)


def batches(stage):
    path = ROOT / ("questions.jsonl" if stage == "first" else "revisions.jsonl")
    rows = json_lines(path)
    return [(stage, i//SIZE, rows[i:i+SIZE]) for i in range(0,len(rows),SIZE)]


def run(stage, pilot=False):
    jobs = batches(stage)
    if pilot:
        job(*jobs[0])
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(job, *j) for j in jobs]
        try:
            for f in concurrent.futures.as_completed(futures):
                f.result()
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def candidates(tk, stage):
    found = {}
    for _, ix, questions in batches(stage):
        answers = read(ROOT / f"batches/{stage}/{ix:03}.json")["solutions"]
        for q, ans in zip(questions, answers, strict=True):
            assert ans["id"] == q["item_id"]
            answer = str(Fraction(ans["answer"].replace(",", "").strip()))
            work = ans["work"].strip()
            notes = [s.strip() for s in ans["notes"]]
            choices = []
            for count in range(4):
                for ixes in itertools.combinations(range(3), count):
                    parts = [work, *(notes[i] for i in ixes), "Final answer: "+answer]
                    text = "\n\n".join(parts)
                    ids, offset = full_ids(tk, q["question"], text)
                    n = len(ids)-offset
                    choices.append(dict(text=text, tokens=n, answer=answer, notes=ixes, stage=stage,
                                        error=abs(n-q["target_tokens"])))
            found[ans["id"]] = min(choices,key=lambda r:r["error"])
    return found


def choose(revise=False):
    tk = tokenizer()
    first = candidates(tk,"first")
    qs = json_lines(ROOT/"questions.jsonl")
    if revise:
        rows = []
        for q in qs:
            a = first[q["item_id"]]
            if a["error"] > max(12,.15*q["target_tokens"]):
                rows.append(dict(**q,feedback=f'The nearest complete version measured {a["tokens"]} tokens. Aim at {q["target_tokens"]}.'))
        frozen(ROOT/"revisions.jsonl",encode_lines(rows))
        print("length-only revisions",len(rows),flush=True)
        return
    revised = candidates(tk,"length")
    ctrl = {r["item_id"]:r for r in json_lines(ROOT/"controls.jsonl")}
    refs = {r["item_id"]:Fraction(r["gold"]) for r in json_lines(PRIOR/"refs/train.jsonl")}
    all_rows, selected, audit = [], [], []
    for q in qs:
        k = q["item_id"]
        c = ctrl[k]
        a = min([first[k]] + ([revised[k]] if k in revised else []),key=lambda r:r["error"])
        assert len(full_ids(tk,q["question"],a["text"])[0]) <= 3072
        row = dict(item_id=k, question=q["question"], short=c["short"], detailed=a["text"], deepseek=c["deepseek"])
        all_rows.append(row)
        if c["subset"]:
            selected.append(row)
        audit.append(dict(item_id=k, target=q["target_tokens"], actual=a["tokens"], stage=a["stage"], notes=a["notes"],
                          astra_value=a["answer"], first_value=first[k]["answer"], deepseek_value=c["deepseek_answer"],
                          gold=str(refs[k]), subset=c["subset"]))
    for name, rows in [("all480",all_rows),("matched467",selected)]:
        frozen(ROOT/name/"targets.jsonl",encode_lines(rows))
    frozen(ROOT/"teacher_audit.jsonl", encode_lines(audit))
    print("final targets",len(all_rows),len(selected),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","pilot","collect","revision_list","revise","targets"])
    action=parser.parse_args().action
    if action=="prepare": prepare()
    if action=="pilot": run("first",pilot=True)
    if action=="collect": run("first")
    if action=="revision_list": choose(revise=True)
    if action=="revise": run("length")
    if action=="targets": choose()
