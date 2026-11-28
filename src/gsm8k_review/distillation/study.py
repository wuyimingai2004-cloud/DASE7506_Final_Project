"""Frozen teacher-to-single-pass distillation study on disjoint GSM8K questions."""
import json
import random
import re
from fractions import Fraction
from pathlib import Path

from ..analyze import json_lines
from ..verification.adaptive_external import encode_lines, frozen
from ..verification.adaptive_vote import FIVE, SAMPLES, winner
from ..verification.consensus import MODEL, num, read, save
from ..verification.worksheet_score import explicit_value

ROOT = Path("experiments/solver_distillation")
SV = Path("experiments/adaptive_review")
SEED = 7526
TRAIN = 512
HOLDOUT = 384
STUDENT = ("distilled", "official")
ARMS = ("base", "teacher", *STUDENT)
SETTINGS = dict(rank=16, alpha=32, epochs=2, learning_rate=1e-4, microbatch=2,
                accumulation=8, max_length=1536, warmup_fraction=0.1, seed=SEED,
                target_modules=["q_proj", "v_proj"], device="single GPU", precision="bfloat16")


def manifest(stage):
    return json_lines(ROOT / "manifests" / f"{stage}.jsonl")


def norm(q):
    return " ".join(q.casefold().split())


def prepare():
    import pyarrow.parquet as pq
    previous = {p for pattern in ("data/manifests/*.jsonl", "experiments/*/manifest.jsonl",
                                   "experiments/*/manifests/*.jsonl") for p in Path(".").glob(pattern)
                if ROOT not in p.parents}
    seen = {norm(r["question"]) for p in previous for r in json_lines(p)}
    def take(split, count, seed):
        path, = Path("data/source/main").glob(f"{split}-*.parquet")
        rows = pq.read_table(path).to_pylist()
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        picked = []
        for i in order:
            r = rows[i]
            q = norm(r["question"])
            if q in seen:
                continue
            seen.add(q)
            picked.append(dict(item_id=f"{split}-{i}", **r))
            if len(picked) == count:
                break
        return picked
    training = take("train", TRAIN, SEED)
    # Keep one source split for the entire held-out comparison.
    test = take("test", HOLDOUT, SEED + 1)
    held = test if len(test) == HOLDOUT else take("train", HOLDOUT, SEED + 2)
    assert len(training) == TRAIN and len(held) == HOLDOUT
    for stage, rows in [("train", training), ("held", held)]:
        frozen(ROOT / f"manifests/{stage}.jsonl", encode_lines(
            {k:r[k] for k in ("item_id", "question")} for r in rows))
        frozen(ROOT / f"refs/{stage}.jsonl", encode_lines(
            dict(item_id=r["item_id"], official=r["answer"], gold=r["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
            for r in rows))
    frozen(ROOT / "manifests/svamp.jsonl", (SV / "manifest.jsonl").read_bytes())
    prior = read(SV / "protocol.json")
    cfg = dict(seed=SEED, train=TRAIN, held=HOLDOUT, held_source=held[0]["item_id"].split("-")[0],
               old_manifests=sorted(map(str, previous)), system=prior["system"], prompts=prior["prompts"],
               model_revision=prior["model_revision"], model=str(MODEL), lora=SETTINGS,
               teacher="B and independent R; if disagreement or unreadable, add three sampled B completions; historical plurality rule.",
               train_filter="Teacher winner correct vs independent GSM8K label. Shortest complete correct consumed trace with visible working. Both arms use exactly same IDs.",
               format="Official rationales remove inline calculator annotations and share the target final-answer format.",
               inference="Greedy one pass, 512-token cap for both students and B. Teacher S uses temperature .7, top_p .95, n=3, seed 7526 + row index.",
               endpoint="Paired single-pass numerical EM vs raw single-pass B on the entire fresh held split, plus official SFT and teacher. SVAMP historical secondary.",
               stopping="One fixed LoRA configuration, no checkpoint selection. Report negative results. Ambiguous answers get blind final-number transcription.")
    frozen(ROOT / "protocol.json", (json.dumps(cfg, indent=2)+"\n").encode())
    print("prepared", TRAIN, HOLDOUT, cfg["held_source"], flush=True)


def messages(question, key="B"):
    cfg = read(ROOT / "protocol.json")
    return [dict(role="system", content=cfg["system"]),
            dict(role="user", content=question+"\n\n"+cfg["prompts"][key])]


def disputed(candidates):
    b = num(candidates["B"]["reply"])
    return b is None or b != num(candidates["R"]["reply"])


def teacher_key(cs):
    if not disputed(cs):
        return "B"
    return winner({k:num(v["reply"]) for k,v in cs.items()}, FIVE, 2)


def records(stage, ident):
    folder = ROOT / "outputs" / stage
    cs = {k:read(folder / f"{ident}.{k}.json") for k in ("B", "R")}
    if disputed(cs):
        sample = read(folder / f"{ident}.S.json")
        cs.update({k:{**v, "input_tokens":sample["input_tokens"]} for k,v in zip(SAMPLES, sample["samples"], strict=True)})
    return cs


def select():
    from collections import Counter
    counts = Counter()
    refs = {r["item_id"]:r for r in json_lines(ROOT / "refs/train.jsonl")}
    rows = []
    for item in manifest("train"):
        ident = item["item_id"]
        cs = records("train", ident)
        g = Fraction(refs[ident]["gold"])
        counts["initial_correct"] += explicit_value(cs["B"]["reply"]) == g
        if explicit_value(cs[teacher_key(cs)]["reply"]) != g:
            continue
        counts["teacher_correct"] += 1
        valid = [(v["output_tokens"], k) for k,v in cs.items() if explicit_value(v["reply"]) == g
                 and v["stop"] == "stop" and len(v["reply"].strip().splitlines()) >= 2]
        if not valid:
            continue
        _, key = min(valid)
        rationale, final = refs[ident]["official"].rsplit("####", 1)
        official = re.sub(r"<<[^<>]*>>", "", rationale).strip()+"\nFinal answer: "+final.strip().replace(",", "")
        assert explicit_value(official) == g
        rows.append(dict(**item, distilled=cs[key]["reply"], official=official, source=key,
                         initial_correct=explicit_value(cs["B"]["reply"]) == g))
    assert rows
    frozen(ROOT / "targets.jsonl", encode_lines(rows))
    save(ROOT / "selection.json", dict(**counts, retained=len(rows), repaired_retained=sum(not r["initial_correct"] for r in rows)))
    print("selection", read(ROOT / "selection.json"), flush=True)


if __name__ == "__main__":
    import sys
    {"prepare":prepare, "select":select}[sys.argv[1]]()
