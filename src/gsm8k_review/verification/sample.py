"""Freeze a nonoverlapping development and confirmation sample."""
import hashlib
import json
from pathlib import Path
import random

from ..prepare import freeze, jsonl
from .policy import INDEPENDENT, ADJUDICATE
import pyarrow.parquet as pq

ROOT = Path("experiments/evidence_review")


def main():
    original = json.loads(Path("config/protocol.json").read_text())
    used = set()
    for old in ("pilot","test"):
        path = Path(f"data/manifests/{old}.jsonl")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original["sha256"][str(path)]
        used.update(json.loads(line)["question"].strip() for line in path.read_text().splitlines())
    hashes = {}
    for split, stage, size in [("train","dev",60),("test","holdout",200)]:
        file, = Path("data/source/main").glob(f"{split}-*.parquet")
        rows = pq.read_table(file).to_pylist()
        available = []
        for i, row in enumerate(rows):
            q = row["question"].strip()
            if q not in used:
                available.append(i)
        questions, refs = [], []
        rng = random.Random(7507)
        for i in rng.sample(available,len(available)):
            row = rows[i]
            q = row["question"].strip()
            if q in used:
                continue
            used.add(q)
            ident = f"{split}-{i}"
            questions.append(dict(item_id=ident,question=row["question"]))
            refs.append(dict(item_id=ident,gold=row["answer"].rsplit("####",1)[1].strip().replace(",","")))
            if len(refs) == size:
                break
        assert len(questions) == size
        hashes[stage] = freeze(ROOT/f"manifests/{stage}.jsonl",jsonl(questions))
        freeze(ROOT/f"scoring/{stage}.jsonl",jsonl(refs))
    for name, content in [("B",Path("prompts/B.txt").read_text()),("C",Path("prompts/C.txt").read_text()),
                          ("R",INDEPENDENT),("J",ADJUDICATE)]:
        hashes[name] = freeze(ROOT/f"prompts/{name}.txt",content.encode())
    hashes["policy.py"] = hashlib.sha256(Path(__file__).with_name("policy.py").read_bytes()).hexdigest()
    protocol = dict(model_revision=original["model_revision"],dataset_revision=original["dataset_revision"],
        sampling_seed=7507,system=original["system"],sha256=hashes,primary="relaxed numerical accuracy D minus B",
        secondary=["strict accuracy", "D minus C", "independent R", "paired repairs and damage", "token cost"],
        adjudication="Judge sees only the question and B. Require REVISE, error and check fields, and numeric agreement with R. Routing ignores an optional dollar sign, markdown bold or terminal period; scoring both strategies uses the same rules.")
    freeze(ROOT/"protocol.json",(json.dumps(protocol,indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
