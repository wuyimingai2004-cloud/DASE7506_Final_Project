"""Reconstruct original training files from pinned public data and project teacher outputs."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsm8k_review.distillation.r1_study import boxed_value, public_rows
from gsm8k_review.verification.adaptive_external import encode_lines, frozen, prepare as prepare_svamp


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def install_config(name):
    config = Path("configs") / (name.replace("/", "-") + ".json")
    frozen(Path("experiments") / name / "protocol.json", config.read_bytes())


def prepare(mode):
    install_config("blind_consensus")
    prepare_svamp()
    if mode == "verification":
        return
    import pyarrow.parquet as pq
    base = Path("experiments/solver_distillation")
    data = Path("data")
    raw_path, = (data / "source/main").glob("train-*.parquet")
    raw = pq.read_table(raw_path).to_pylist()
    questions = {}
    for stage in ("train", "held"):
        ids = read(data / "splits" / f"gsm8k_{stage}.json")
        manifest, refs = [], []
        for ident in ids:
            split, idx = ident.split("-")
            if split != "train":
                raise ValueError(f"Unexpected source split for {ident}")
            source = raw[int(idx)]
            questions[ident] = source
            manifest.append(dict(item_id=ident, question=source["question"]))
            refs.append(dict(item_id=ident, official=source["answer"],
                             gold=source["answer"].rsplit("####", 1)[1].strip().replace(",", "")))
        frozen(base / f"manifests/{stage}.jsonl", encode_lines(manifest))
        frozen(base / f"refs/{stage}.jsonl", encode_lines(refs))
    frozen(base / "manifests/svamp.jsonl", Path("experiments/adaptive_review/manifest.jsonl").read_bytes())
    install_config("solver_distillation")
    expected = read(data / "target_sha256.json")

    def targets(study, rows):
        payload = encode_lines(rows)
        if hashlib.sha256(payload).hexdigest() != expected[study]:
            raise ValueError(f"Training target checksum differs for {study}")
        frozen(Path("experiments") / study / "targets.jsonl", payload)
        print(f"{study}: {len(rows)} targets, SHA-256 verified")

    self_rows = []
    for teacher in lines(data / "teaching/qwen.jsonl"):
        ident = teacher["item_id"]
        source = questions[ident]
        rationale, final = source["answer"].rsplit("####", 1)
        official = re.sub(r"<<[^<>]*>>", "", rationale).strip() + "\nFinal answer: " + final.strip().replace(",", "")
        self_rows.append(dict(item_id=ident, question=source["question"], distilled=teacher["distilled"],
                              official=official, source=teacher["source"], initial_correct=teacher["initial_correct"]))
    targets("solver_distillation", self_rows)
    if mode == "qwen":
        return
    public = public_rows()
    full, final_text = [], {}
    for teacher in lines(data / "teaching/astra.jsonl"):
        ident = teacher["item_id"]
        q = questions[ident]["question"]
        record, = public[q.strip()]
        work = record["deepseek_r1_response"].strip()
        value = boxed_value(work)
        if value is None:
            raise ValueError(f"Missing teacher answer for {ident}")
        final = work + "\n\nFinal answer: " + str(value)
        final_text[ident] = (q, final, record["deepseek_r1_reasoning"].strip())
        full.append(dict(item_id=ident, question=q, short=teacher["short"], detailed=teacher["detailed"], deepseek=final))
    for size, name in [(375,"r1_distillation"), (467,"r1_distillation_3072")]:
        ids = read(data / "splits" / f"r1_{size}.json")
        rows = []
        for ident in ids:
            q, final, reason = final_text[ident]
            rows.append(dict(item_id=ident, question=q, final_only=final, with_reasoning=reason+"\n\n"+final))
        install_config(name)
        targets(name, rows)
    subset = set(read(data / "splits/r1_467.json"))
    for cohort, rows in [("all480", full), ("matched467", [r for r in full if r["item_id"] in subset])]:
        name = "astra_length_matched/" + cohort
        install_config(name)
        targets(name, rows)
        frozen(Path("experiments") / name / "control_targets.jsonl",
               encode_lines({k:r[k] for k in ("item_id","question","short","deepseek")} for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["verification", "qwen", "all"], default="all", nargs="?")
    p.add_argument("--restore-comparators", action="store_true",
                   help="install the archived raw-Qwen and voting scores used by the student scorers")
    args = p.parse_args()
    prepare(args.mode)
    if args.restore_comparators:
        records = Path("records/frozen_comparators")
        for src in sorted(records.rglob("*")):
            if src.is_file():
                frozen(Path("experiments") / src.relative_to(records), src.read_bytes())
