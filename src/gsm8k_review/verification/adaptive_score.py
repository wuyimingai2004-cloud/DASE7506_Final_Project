"""Replay routes, resolve blinded numeric formatting and score the external study."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction

from ..analyze import json_lines, write_csv
from .adaptive_external import ROOT, encode_lines, messages, strategy_records
from .consensus import read, save
from .worksheet_score import explicit_value, compare

REPORT = ("initial", "ordinary", "old", "sample_vote", "fixed", "adaptive")


def cluster_interval(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["body_group"]].append(r["adaptive"]-r["old"])
    clusters = [(sum(v),len(v)) for v in groups.values()]
    rng = random.Random(7510)
    draws = []
    for _ in range(10000):
        sample = rng.choices(clusters,k=len(clusters))
        numerator, denominator = map(sum,zip(*sample))
        draws.append(100*numerator/denominator)
    draws.sort()
    return dict(groups=len(clusters),low=draws[249],high=draws[9749])


def score(action):
    folder = ROOT/"analysis"
    folder.mkdir(exist_ok=True)
    cfg = read(ROOT/"protocol.json")
    items = json_lines(ROOT/"manifest.jsonl")
    refs, manual = {}, {}
    if action == "score":
        path = ROOT/"scoring/reference.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["sha256"]["reference"]
        refs = {r["item_id"]:r for r in json_lines(path)}
        choices = json_lines(folder/"format_decisions.jsonl")
        manual = {r["key"]:r["value"] for r in choices}
        assert len(manual) == len(choices)
    rows, queue = [], {}
    totals = defaultdict(Counter)
    for item in items:
        i,q = item["item_id"],item["question"]
        dest=ROOT/"runs"
        h={}
        for k in ("B","R","V","S","C"):
            msg=messages(k,q,h,cfg)
            path=dest/f"{i}.{k}.json"
            assert path.exists() == (msg is not None)
            if msg is not None:
                h[k]=read(path)
                assert h[k]["messages"]==msg and h[k]["item_id"]==i and h[k]["condition"]==k
        replies, policies, reason = strategy_records(h)
        stored=read(dest/f"{i}.decision.json")
        assert stored == json.loads(json.dumps(dict(policies=policies,old_reason=reason)))
        ref=refs.get(i,{})
        row=dict(item_id=i,body_group=ref.get("body_group"),gold=ref.get("gold"))
        for method in REPORT:
            src, calls = policies[method]
            text=replies[src]
            val=explicit_value(text)
            if val is None:
                key=hashlib.sha256((q+"\n"+text).encode()).hexdigest()
                queue[key]=dict(key=key,question=q,reply=text)
                if manual.get(key) is not None:
                    val=Fraction(manual[key])
            if action != "score":
                continue
            row[method+"_source"]=src
            row[method+"_value"]=str(val) if val is not None else ""
            row[method]=int(val == Fraction(ref["gold"]))
            total=totals[method]
            total["completions"]+=len(calls)
            for label in calls:
                sample=label.startswith("S")
                x=h["S" if sample else label]
                total["input_tokens"]+=x["input_tokens"]
                total["output_tokens"]+=x["samples"][int(label[1])-1]["output_tokens"] if sample else x["output_tokens"]
        row["early_stop"]=int(len(policies["adaptive"][1])==2)
        rows.append(row)
    if action == "queue":
        (folder/"format_queue.jsonl").write_bytes(encode_lines(queue[k] for k in sorted(queue)))
        print("Anonymous formatting exceptions:",len(queue))
        return
    assert len(rows)==len(refs)==cfg["count"] and set(manual)==set(queue)
    pairs=[("old","adaptive"),("initial","adaptive"),("initial","old"),("initial","ordinary"),
           ("initial","sample_vote"),("initial","fixed"),("fixed","adaptive"),("sample_vote","adaptive")]
    summary=dict(n=len(rows), scores={k:sum(r[k] for r in rows) for k in REPORT},
             paired={a+"->"+b:compare(rows,a,b) for a,b in pairs}, clustered_primary=cluster_interval(rows),
             early_stop=sum(r["early_stop"] for r in rows), totals=dict(totals), exceptions=len(queue))
    write_csv(folder/"items.csv",rows)
    save(folder/"summary.json",summary)
    print(summary["scores"],summary["clustered_primary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["queue","score"])
    score(parser.parse_args().action)
