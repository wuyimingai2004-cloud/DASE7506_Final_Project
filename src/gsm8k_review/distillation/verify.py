"""Audit split isolation and completeness without accessing held-out gold labels."""
import sys
from pathlib import Path

from .study import ROOT, STUDENT, json_lines, manifest, norm, read, records


def verify(arm):
    cfg = read(ROOT/"protocol.json")
    old = {norm(row["question"]) for p in cfg["old_manifests"] for row in json_lines(Path(p))}
    train, held, svamp = [[norm(x["question"]) for x in manifest(key)] for key in ("train","held","svamp")]
    assert len(set(train)) == len(train) == cfg["train"] and len(set(held)) == len(held) == cfg["held"]
    assert not set(train+held) & old and set(train).isdisjoint(held) and set(svamp).isdisjoint(train+held)
    for stage in (("train","held") if arm == "base" else ("held","svamp")):
        for item in manifest(stage):
            ident = item["item_id"]
            if arm == "base":
                cs = records(stage,ident)
                assert all(v["input_tokens"]>0 and v["output_tokens"]>0 for v in cs.values())
            else:
                assert arm in STUDENT
                row = read(ROOT/"outputs"/stage/f"{ident}.{arm}.json")
                assert row["item_id"] == ident and row["input_tokens"]>0 and row["output_tokens"]>0
    print(arm, "all required predictions present; splits disjoint", flush=True)


if __name__=="__main__":
    try:
        verify(sys.argv[1])
    except FileNotFoundError as exc:
        print("Pending output:", exc.filename,flush=True)
        sys.exit(1)
