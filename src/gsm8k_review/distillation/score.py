"""Score paired predictions with label-blind reading of ambiguous numeric formats."""
import csv
import hashlib
import sys
from collections import Counter
from fractions import Fraction

from ..analyze import write_csv
from ..verification.worksheet_score import compare
from .study import (ARMS, ROOT, STUDENT, SV, encode_lines, explicit_value, frozen, json_lines,
                    manifest, read, records, save, teacher_key)


def stages(mode):
    folder = ROOT / "analysis"
    folder.mkdir(exist_ok=True)
    for stage in ("held","svamp"):
        out = folder/stage
        out.mkdir(exist_ok=True)
        manual_file = out/"decisions.jsonl"
        manual = {r["key"]:r["value"] for r in json_lines(manual_file)} if manual_file.exists() else {}
        historical = {}
        if stage == "svamp":
            with (SV/"analysis/items.csv").open() as fh:
                historical = {r["item_id"]:r for r in csv.DictReader(fh)}
        elif mode == "score":
            reference = {r["item_id"]:r["gold"] for r in json_lines(ROOT/"refs/held.jsonl")}
        queue, rows = {}, []
        totals = {k:Counter() for k in ARMS}
        if historical:
            old = read(SV/"analysis/summary.json")
            for arm, prior in [("base","initial"),("teacher","adaptive")]:
                totals[arm].update(old["totals"][prior])
        for item in manifest(stage):
            ident, q = item["item_id"], item["question"]
            row = dict(item_id=ident)
            if mode == "score":
                row["gold"] = historical[ident]["gold"] if historical else reference[ident]
            def record(arm,chosen,charged):
                val = explicit_value(chosen["reply"])
                if val is None:
                    digest = hashlib.sha256((q+"\n"+chosen["reply"]).encode()).hexdigest()
                    queue[digest] = dict(key=digest,question=q,reply=chosen["reply"])
                    if manual.get(digest) is not None:
                        val = Fraction(manual[digest])
                if mode == "score":
                    row[arm+"_value"] = "" if val is None else str(val)
                    row[arm] = int(val == Fraction(row["gold"]))
                for v in charged:
                    totals[arm].update(completions=1,input_tokens=v["input_tokens"],output_tokens=v["output_tokens"])
            if historical:
                if mode == "score":
                    for arm,old_name in (("base","initial"),("teacher","adaptive")):
                        row[arm] = int(historical[ident][old_name])
                        row[arm+"_value"] = historical[ident][old_name+"_value"]
            else:
                cs = records(stage,ident)
                record("base",cs["B"],[cs["B"]])
                record("teacher",cs[teacher_key(cs)],cs.values())
            for arm in STUDENT:
                prediction = read(ROOT/"outputs"/stage/f"{ident}.{arm}.json")
                assert prediction["item_id"] == ident
                record(arm,prediction,[prediction])
            rows.append(row)
        frozen(out/"format_queue.jsonl", encode_lines(queue[k] for k in sorted(queue)))
        if mode == "queue":
            print(stage, "blind exceptions", len(queue))
            continue
        assert set(queue) == set(manual)
        assert len({r["item_id"] for r in rows}) == len(rows)
        pairs = [("base","teacher"),("base","distilled"),("base","official"),("official","distilled"),
                 ("teacher","distilled"),("teacher","official")]
        summary = dict(n=len(rows),scores={a:sum(r[a] for r in rows) for a in ARMS},costs=totals,
                       paired={a+"_to_"+b:compare(rows,a,b) for a,b in pairs},exceptions=len(queue))
        write_csv(out/"items.csv",rows)
        save(out/"summary.json",summary)
        print(stage,summary["scores"],flush=True)


def training_cost():
    by_key = Counter()
    seconds = tokens_in = tokens_out = 0
    for item in manifest("train"):
        ident = item["item_id"]
        cs = records("train",ident)
        for k,v in cs.items():
            tokens_in += v["input_tokens"]
            tokens_out += v["output_tokens"]
            by_key[k] += 1
        for key in ("B","R","S"):
            path = ROOT/"outputs/train"/f"{ident}.{key}.json"
            if path.exists():
                seconds += read(path)["seconds_share"]
    save(ROOT/"analysis/teacher_cost.json",dict(generation_seconds=seconds,input_tokens=tokens_in,
         output_tokens=tokens_out,completions=sum(by_key.values()),by_key=by_key,
         base_load_seconds=read(ROOT/"runtime/base.json")["load_seconds"]))


if __name__ == "__main__":
    stages(sys.argv[1])
    training_cost()
