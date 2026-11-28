"""Freeze seeded question manifests, isolated references, and literal plan prompts."""
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as parquet

from .download import DATA_REV, MODEL_REV


def freeze(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Conflicting frozen artifact: {path}")
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def main():
    digests = {}
    for condition in "ABC":
        path = Path(f"prompts/{condition}.txt")
        digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    references = []
    for split, stage, count in [("train", "pilot", 20), ("test", "test", 200)]:
        source, = Path("data/source/main").glob(f"{split}-*.parquet")
        records = parquet.read_table(source).to_pylist()
        questions = []
        for index in random.Random(7506).sample(range(len(records)), count):
            item = records[index]
            item_id = f"{split}-{index}"
            questions.append(dict(item_id=item_id, split=split, row_id=index, question=item["question"]))
            text = item["answer"]
            gold = text.rsplit("####", 1)[1].strip().replace(",", "")
            references.append(dict(item_id=item_id, reference_solution=text, gold_value=gold,
                                   operation_count=len(re.findall(r"<<[^>]*>>", text))))
        path = Path(f"data/manifests/{stage}.jsonl")
        digests[str(path)] = freeze(path, jsonl(questions))
    digests["data/scoring/reference.jsonl"] = freeze(Path("data/scoring/reference.jsonl"), jsonl(references))
    freeze(Path("config/protocol.json"), (json.dumps(dict(
        model_revision=MODEL_REV, dataset_revision=DATA_REV, seed=7506,
        temperature=0, max_tokens=512, batch_size=10, dtype="bfloat16",
        system="You are a helpful assistant.", sha256=digests), indent=2) + "\n").encode())
    print(json.dumps(digests, indent=2))


if __name__ == "__main__":
    main()
