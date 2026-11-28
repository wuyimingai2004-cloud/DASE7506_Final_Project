"""Replay decisions, collect blinded formatting exceptions and score matched strategies."""
import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction

from ..analyze import json_lines, write_csv
from ..scoring import NUMBER, paired_counts, parse
from .consensus import num, read, save
from .equations import calculate
from .worksheet_study import CONDITIONS, ROOT, decision, required_messages

STRATEGIES = ("B", "C", "R", "E", "old", "new", "vote")


def explicit_value(reply):
    value = num(reply)
    if value is not None:
        return Fraction(value)
    last = next((x.strip() for x in reversed(reply.splitlines()) if x.strip()), "")
    # One labelled value with optional currency, emphasis or a short alphabetic unit.
    match = re.search(r"(?i)\bfinal answer\s*:\s*[*$ ]*(" + NUMBER +
                      r")\s*[* ]*(?:[a-zA-Z]+(?: [a-zA-Z]+){0,2})?[.!* ]*$", last)
    if match and len(re.findall(r"(?i)\bfinal answer\b", last)) == 1:
        return Fraction(match[1].replace(",", ""))
    return None


def collected(stage):
    cfg = read(ROOT / "protocol.json")
    dest = ROOT / "runs" / stage
    for item in json_lines(ROOT / f"manifests/{stage}.jsonl"):
        ident, question = item["item_id"], item["question"]
        h = {}
        for cond in CONDITIONS:
            path = dest / f"{ident}.{cond}.json"
            msgs = required_messages(cond, question, h, cfg)
            assert path.exists() == (msgs is not None), (ident, cond)
            if msgs is None:
                continue
            h[cond] = read(path)
            assert h[cond]["messages"] == msgs and h[cond]["item_id"] == ident
        assert calculate(h["E"]["reply"], h["E"]["stop"]) == (h["E"]["value"], h["E"]["error"])
        chosen = decision(h)
        assert chosen == read(dest / f"{ident}.decision.json")
        yield ident, question, h, chosen


def semantic_values(question, h, chosen, unresolved, manual):
    values = {}
    texts = {c: h[c]["reply"] for c in ("B", "C", "R")}
    texts["vote"] = h["S"]["samples"][chosen["vote_sample"]]["reply"]
    for key, text in texts.items():
        value = explicit_value(text)
        if value is None:
            digest = hashlib.sha256((question + "\n" + text).encode()).hexdigest()
            unresolved[digest] = dict(key=digest, question=question, reply=text)
            record = manual.get(digest)
            if record and record["value"] is not None:
                value = Fraction(record["value"])
        values[key] = value
    worksheet = h["E"]["value"]
    values["E"] = Fraction(worksheet) if worksheet is not None else None
    values.update(old=values[chosen["old"]], new=values[chosen["new"]])
    return values


def costs(h, chosen, totals):
    calls = {"B": "B", "C": "BC", "R": "R", "E": "E", "old": "BR", "new": "BE", "vote": "S"}
    for strategy in ("old", "new"):
        if chosen[strategy+"_reason"] in ("third_not_supporting", "corroborated"):
            calls[strategy] += "V"
    for strategy, components in calls.items():
        for c in components:
            x = h[c]
            count = 3 if c == "S" else 1
            total_out = sum(y["output_tokens"] for y in x["samples"]) if c == "S" else x["output_tokens"]
            totals[strategy].update(calls=count, inputs=count*x["input_tokens"], outputs=total_out,
                                    seconds=x["batch_seconds"]/x["batch_n"])


def compare(rows, first, second):
    cells = Counter((r[first], r[second]) for r in rows)
    return paired_counts(*(cells[k] for k in [(1,1), (1,0), (0,1), (0,0)]))


def process(stage, mode):
    folder = ROOT / "analysis" / stage
    folder.mkdir(parents=True, exist_ok=True)
    manual_path = folder / "format_decisions.jsonl"
    manual_rows = json_lines(manual_path) if manual_path.exists() else []
    manual = {r["key"]: r for r in manual_rows}
    assert len(manual) == len(manual_rows)
    refs = {}
    if mode == "score":
        refs = {r["item_id"]: Fraction(r["gold"]) for r in json_lines(ROOT / f"scoring/{stage}.jsonl")}
    rows, pending = [], {}
    totals = {s: Counter() for s in STRATEGIES}
    strict, gates, errors = Counter(), {"old": Counter(), "new": Counter()}, Counter()
    for ident, question, h, chosen in collected(stage):
        values = semantic_values(question, h, chosen, pending, manual)
        if mode == "queue":
            continue
        gold = refs[ident]
        row = dict(item_id=ident, gold=str(gold), old_source=chosen["old"], new_source=chosen["new"],
                   old_reason=chosen["old_reason"], new_reason=chosen["new_reason"], vote_sample=chosen["vote_sample"])
        for key in STRATEGIES:
            row[key+"_value"] = str(values[key]) if values[key] is not None else ""
            row[key] = int(values[key] == gold)
        rows.append(row)
        costs(h, chosen, totals)
        for c in ("B", "C", "R"):
            strict[c] += int(parse(h[c]["reply"])[1] == gold)
        for s in gates:
            gates[s][chosen[s+"_reason"]] += 1
        if h["E"]["error"]:
            errors[h["E"]["error"]] += 1
    if mode == "queue":
        queue = [pending[k] for k in sorted(pending)]
        (folder / "format_queue.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in queue))
        print(stage, "masked formatting decisions required:", len(queue))
        return
    if set(manual) != set(pending):
        raise ValueError(f"Format review incomplete: need {len(pending)} matching entries; found {len(manual)}.")
    assert len(rows) == len(refs) == len({r["item_id"] for r in rows})
    write_csv(folder / "item_scores.csv", rows)
    pairs = [("old","new"), ("B","new"), ("B","old"), ("B","C"), ("B","E"), ("B","R"),
             ("B","vote"), ("R","E"), ("vote","new"), ("C","new")]
    n = len(rows)
    summary = dict(n=n, scores={s:sum(r[s] for r in rows) for s in STRATEGIES},
                   pairs={a+"->"+b:compare(rows,a,b) for a,b in pairs},
                   candidate_diagnostics={}, strict_prose=strict, format_reviewed=len(manual),
                   gates=gates, invalid_worksheets=sum(errors.values()), calculation_errors=dict(errors),
                   costs={s:{k:v/n for k,v in total.items()} for s,total in totals.items()})
    for candidate, review in (("R", "old"), ("E", "new")):
        initial_errors = [r for r in rows if not r["B"]]
        summary["candidate_diagnostics"][candidate] = dict(initial_errors=len(initial_errors),
            candidate_correct=sum(r[candidate] for r in initial_errors),
            accepted_correct=sum(r[review] for r in initial_errors))
    save(folder / "summary.json", summary)
    print(stage, n, summary["scores"], "invalid worksheets", sum(errors.values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["queue", "score"])
    ap.add_argument("stage", choices=["dev", "test"])
    args = ap.parse_args()
    process(args.stage, args.action)
