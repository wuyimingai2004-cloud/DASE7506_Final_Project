"""Prepare question-only manifests and run the paired worksheet comparison."""
import argparse
import fcntl
import hashlib
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from ..analyze import json_lines
from .consensus import MODEL, THIRD, decide, num, read, save
from .equations import PROMPT, calculate

ROOT = Path("experiments/worksheet_review")
PRIOR = Path("experiments/blind_consensus")
CONDITIONS = ("B", "C", "R", "E", "V", "S")
VOTE_SEED = 7509


def prepare():
    import pyarrow.parquet as pq
    from ..prepare import freeze, jsonl
    prior = read(PRIOR / "protocol.json")
    old = Path("experiments/evidence_review/manifests")
    earlier = [Path("data/manifests/pilot.jsonl"), Path("data/manifests/test.jsonl"),
               old / "dev.jsonl", old / "holdout.jsonl", PRIOR / "manifest.jsonl"]
    used = {x["question"].strip() for path in earlier for x in json_lines(path)}
    hashes = {}
    for stage, split in [("dev", "train"), ("test", "test")]:
        file, = Path("data/source/main").glob(split + "-*.parquet")
        rows = pq.read_table(file).to_pylist()
        indices = list(range(len(rows)))
        random.Random(VOTE_SEED).shuffle(indices)
        items, refs = [], []
        for i in indices:
            row = rows[i]
            question = row["question"].strip()
            if question in used:
                continue
            used.add(question)
            item_id = f"{split}-{i}"
            items.append(dict(item_id=item_id, question=row["question"]))
            refs.append(dict(item_id=item_id, gold=row["answer"].rsplit("####", 1)[1].strip().replace(",", "")))
            if stage == "dev" and len(items) == 48:
                break
        hashes[stage] = freeze(ROOT / f"manifests/{stage}.jsonl", jsonl(items))
        freeze(ROOT / f"scoring/{stage}.jsonl", jsonl(refs))
    protocol = dict(system=prior["system"], prompts={**prior["prompts"], "E": PROMPT},
                    model_revision=prior["model_revision"], manifests=hashes, seed=VOTE_SEED,
                    primary="Paired numerical accuracy of the equation-gated strategy versus the prose-gated strategy.",
                    secondary="Each strategy versus initial B; candidate correction and gate retention; costs. C is ordinary review.",
                    reference="Same model and blind V; V is shared when both gates request it. C receives the exact stored B.",
                    voting="Three samples of prompt B, temperature 0.7, top_p 0.95. A numerical majority wins; ties use sample one.",
                    scoring="Exact final numerical value. A failed worksheet is unavailable. Masked format exceptions in prose are resolved without reference answers. Strict scores for prose separately.",
                    stopping="48 new train items for development; once fixed, evaluate all remaining unique test questions once, irrespective of effect.")
    freeze(ROOT / "protocol.json", (json.dumps(protocol, indent=2) + "\n").encode())


def worksheet_gate(initial, worksheet, third=None):
    stored = worksheet["value"]
    if stored is None:
        return "B", "candidate_unparseable"
    candidate = Fraction(stored)
    if candidate == num(initial):
        return "B", "agreement"
    if third is None:
        return None, "needs_third"
    if candidate == num(third):
        return "E", "corroborated"
    return "B", "third_not_supporting"


def required_messages(cond, question, history, cfg):
    ps = cfg["prompts"]
    prompt = ps["B" if cond in ("C", "S") else cond]
    if cond == "V":
        r = decide(history["B"]["reply"], history["R"]["reply"])
        e = worksheet_gate(history["B"]["reply"], history["E"])
        if r[0] and e[0]:
            return None
    messages = [dict(role="system", content=cfg["system"]),
                dict(role="user", content=question + "\n\n" + prompt)]
    if cond == "C":
        messages.extend([dict(role="assistant", content=history["B"]["reply"]), dict(role="user", content=ps["C"])])
    return messages


def vote(samples):
    values = [num(x["reply"]) for x in samples]
    counts = Counter(n for n in values if n is not None)
    if counts:
        winner, count = counts.most_common(1)[0]
        if count >= 2:
            return values.index(winner)
    return 0


def decision(h):
    initial, plain = h["B"]["reply"], h["R"]["reply"]
    third = h["V"]["reply"] if "V" in h else None
    old, old_reason = decide(initial, plain, third)
    new, new_reason = worksheet_gate(initial, h["E"], third)
    assert old and new
    return dict(old=old, old_reason=old_reason, new=new, new_reason=new_reason,
                vote_sample=vote(h["S"]["samples"]))


def run(stage):
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    cfg = read(ROOT / "protocol.json")
    manifest = ROOT / f"manifests/{stage}.jsonl"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == cfg["manifests"][stage]
    dest = ROOT / "runs" / stage
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = read(MODEL / "generation_config.json")["eos_token_id"]
    greedy = SamplingParams(temperature=0, max_tokens=512, stop_token_ids=eos)
    engine_args = dict(dtype="bfloat16", max_model_len=4096, max_num_seqs=30, kv_cache_memory_bytes=1536*1024**2,
                       enforce_eager=True, seed=7506, generation_config="vllm", gpu_memory_utilization=0.30)
    engine = LLM(model=str(MODEL), **engine_args)
    save(ROOT / f"runtime/{stage}.json", dict(vllm=vllm.__version__, torch=torch.__version__,
         gpu=torch.cuda.get_device_name(), model=str(MODEL), engine=engine_args, greedy_max_tokens=512,
         sampled=dict(n=3, temperature=0.7, top_p=0.95, seed="7509 + dataset row index", max_tokens=512)))
    items = json_lines(manifest)
    for offset in range(0, len(items), 10):
        group = items[offset:offset+10]
        histories = {x["item_id"]: {} for x in group}
        for cond in CONDITIONS:
            todo, prompts = [], []
            for item in group:
                ident = item["item_id"]
                path = dest / f"{ident}.{cond}.json"
                msgs = required_messages(cond, item["question"], histories[ident], cfg)
                if msgs is None:
                    assert not path.exists()
                    continue
                if path.exists():
                    row = read(path)
                    assert row["messages"] == msgs and row["condition"] == cond
                    histories[ident][cond] = row
                    continue
                tokens = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
                assert len(tokens) + 512 <= 4096
                todo.append((ident, path, msgs))
                prompts.append(dict(prompt_token_ids=tokens))
            if not todo:
                continue
            params = greedy
            if cond == "S":
                params = [SamplingParams(n=3, temperature=0.7, top_p=0.95, max_tokens=512, stop_token_ids=eos,
                          seed=VOTE_SEED+int(ident.split("-")[-1])) for ident, _, _ in todo]
            start = perf_counter()
            outputs = engine.generate(prompts, params, use_tqdm=False)
            seconds = perf_counter() - start
            for (ident, path, msgs), output in zip(todo, outputs, strict=True):
                samples = [dict(reply=x.text, output_tokens=len(x.token_ids), stop=x.finish_reason)
                           for x in sorted(output.outputs, key=lambda x: x.index)]
                row = dict(item_id=ident, condition=cond, messages=msgs, input_tokens=len(output.prompt_token_ids),
                           batch_n=len(todo), batch_seconds=seconds)
                if cond == "S":
                    assert len(samples) == 3
                    row["samples"] = samples
                else:
                    row.update(samples[0])
                if cond == "E":
                    row["value"], row["error"] = calculate(row["reply"], row["stop"])
                save(path, row)
                histories[ident][cond] = row
        for ident, history in histories.items():
            save(dest / f"{ident}.decision.json", decision(history))
        print(f"{stage}: {offset+len(group)}/{len(items)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("stage", choices=["dev", "test"], nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.stage:
        run(args.stage)
    else:
        parser.error("run requires a stage")
