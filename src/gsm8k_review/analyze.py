"""Validate complete raw generations and summarize paired accuracy and inference cost."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .scoring import check_examples, number, paired_counts, parse


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "test"])
    stage = parser.parse_args().stage
    check_examples()
    items = json_lines(Path(f"data/manifests/{stage}.jsonl"))
    refs = {x["item_id"]: x for x in json_lines(Path("data/scoring/reference.jsonl"))}
    src = Path("runs") / stage
    dest = Path("analysis") / stage
    dest.mkdir(parents=True, exist_ok=True)
    overrides = dest / "format_decisions.jsonl"
    choices = {x["response_id"]: x for x in json_lines(overrides)} if overrides.exists() else {}
    steps_file = dest / "a_steps_decisions.jsonl"
    steps = {x["response_id"]: x for x in json_lines(steps_file)} if steps_file.exists() else {}
    steps_queue = []
    reviewed, rows, review_queue, by_id = set(), [], [], {}
    assert len(list(src.glob("*.json"))) == len(items)*3
    batch_times = {}
    for item in items:
        ident = item["item_id"]
        ref = refs[ident]
        by_id[ident] = {}
        for cond in "ABC":
            response = json.loads((src/f"{ident}.{cond}.json").read_text())
            assert response["item_id"] == ident and response["condition"] == cond
            assert response["messages"][1]["content"].startswith(item["question"]+"\n\n")
            if cond == "B":
                original = response
            if cond == "C":
                assert response["b_response_id"] == original["response_id"]
                assert response["b_sha256"] == hashlib.sha256(original["reply"].encode()).hexdigest()
                assert response["messages"][:-2] == original["messages"]
                assert response["messages"][-2] == dict(role="assistant", content=original["reply"])
            last, strict, nlines = parse(response["reply"])
            relaxed = strict
            rid = response["response_id"]
            if strict is None:
                review_queue.append(dict(response_id=rid, item_id=ident, condition=cond,
                    question=item["question"], last=last, reply=response["reply"]))
                if rid in choices:
                    selected = choices[rid]["value"]
                    relaxed = number(selected) if selected is not None else None
                    reviewed.add(rid)
            gold = number(ref["gold_value"])
            row = dict(item_id=ident, condition=cond, response_id=rid, gold=str(gold),
                final_line=last, strict_value=str(strict) if strict is not None else None,
                relaxed_value=str(relaxed) if relaxed is not None else None,
                strict_correct=int(strict == gold), relaxed_correct=int(relaxed == gold),
                reviewed=rid in reviewed, format_failure=strict is None, nlines=nlines,
                operations=ref["operation_count"], stop=response["stop"],
                input_tokens=response["input_tokens"], output_tokens=response["output_tokens"],
                amortized_seconds=response["batch_seconds"]/response["batch_n"])
            if cond == "A" and not (strict is not None and nlines == 1):
                steps_queue.append(dict(response_id=rid, item_id=ident, reply=response["reply"]))
            batch_times[response["batch_id"]] = response["batch_seconds"]
            rows.append(row)
            by_id[ident][cond] = row
    assert set(choices) == reviewed, "Unknown or stale review decision"
    (dest/"format_queue.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in review_queue))
    (dest/"a_steps_queue.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in steps_queue))
    step_ids = {r["response_id"] for r in steps_queue}
    assert set(steps) <= step_ids
    # A relaxed aggregate is published only once every format failure has a decision.
    complete_review = len(reviewed) == len(review_queue)
    write_csv(dest/"scores.csv", rows)
    strategies = []
    for cond in ["A","B","C","B+C"]:
        group = [r for r in rows if r["condition"] == cond[-1]]
        both = [r for r in rows if r["condition"] in ("B","C")] if cond == "B+C" else group
        n = len(group)
        strategies.append(dict(condition=cond, n=n, strict_correct=sum(r["strict_correct"] for r in group),
            relaxed_correct=sum(r["relaxed_correct"] for r in group) if complete_review else None,
            format_failures=sum(r["format_failure"] for r in group), truncations=sum(r["stop"]=="length" for r in group),
            mean_input=sum(r["input_tokens"] for r in both)/n,
            mean_output=sum(r["output_tokens"] for r in both)/n,
            amortized_seconds=sum(r["amortized_seconds"] for r in both)/n))
    write_csv(dest/"strategy_cost.csv", strategies)
    write_csv(dest/"completeness.csv", [dict(condition=r["condition"], expected=len(items), returned=r["n"],
        missing=len(items)-r["n"], truncations=r["truncations"]) for r in strategies[:3]])
    metrics = []
    for rule in (["strict","relaxed"] if complete_review else ["strict"]):
        for first, second in [("A","B"),("B","C")]:
            for label, pairs in [
                ("all",list(by_id.values())),
                ("1-3 operations",[g for g in by_id.values() if 1 <= g["B"]["operations"] <= 3]),
                ("4+ operations",[g for g in by_id.values() if g["B"]["operations"] >= 4])]:
                if not pairs: continue
                key = rule+"_correct"
                cells = Counter((g[first][key],g[second][key]) for g in pairs)
                stats = paired_counts(*(cells[v] for v in [(1,1),(1,0),(0,1),(0,0)]))
                metrics.append(dict(rule=rule, comparison=first+"->"+second, group=label, **stats))
    write_csv(dest/"metrics.csv", metrics)
    cases = {}
    for label, direction in [("repaired",(0,1)),("broke",(1,0))]:
        ids = sorted(i for i,g in by_id.items() if (g["B"]["strict_correct"], g["C"]["strict_correct"]) == direction)
        cases[label] = random.Random(7506).sample(ids,min(10,len(ids)))
    format_only = {}
    if complete_review:
        for label, direction in [("repaired",(0,1)),("broke",(1,0))]:
            format_only[label] = [i for i,g in by_id.items()
                if (g["B"]["strict_correct"],g["C"]["strict_correct"]) == direction
                and g["B"]["relaxed_value"] is not None and g["C"]["relaxed_value"] is not None
                and number(g["B"]["relaxed_value"]) == number(g["C"]["relaxed_value"])]
    result = dict(stage=stage, n=len(items), raw_replies=len(rows), checked_parent_links=len(items),
        format_queue=len(review_queue), format_reviewed=len(reviewed), format_only=format_only,
        strategies=strategies, paired=[m for m in metrics if m["group"]=="all"], sampled_case_ids=cases,
        a_one_line_as_requested=sum(r["nlines"]==1 and not r["format_failure"] for r in rows if r["condition"]=="A"),
        a_visible_steps=sum(r["shows_steps"] for r in steps.values()) if set(steps)==step_ids else None,
        generation_batch_seconds=sum(batch_times.values()))
    (dest/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
