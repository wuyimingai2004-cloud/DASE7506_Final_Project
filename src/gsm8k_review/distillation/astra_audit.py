"""Verify the teacher selected by the CLI and summarize successful and retried calls."""
import json
import os
from collections import Counter
from pathlib import Path

from .astra_teacher import EFFORT, MODEL, ROOT, STAGES, batch_jobs, read, save


def audit():
    batches=[(stage,ROOT/"batches"/stage/f"{i:03}.json") for stage in STAGES for _,i,_ in batch_jobs(stage)]
    successes=[(stage,read(path)) for stage,path in batches]
    wanted={b["thread"] for _,b in successes}
    assert len(wanted)==len(successes)
    traces={}
    for path in Path(os.environ["ASTRA_SESSION_DIR"]).glob("*/*/*/rollout-*.jsonl"):
        ident=path.stem[-36:]
        if ident not in wanted:continue
        contexts=[]
        with path.open() as fh:
            for line in fh:
                e=json.loads(line)
                if e["type"]=="turn_context":
                    contexts.append({key:e["payload"].get(key) for key in ("model","effort")})
        assert contexts and all(v==dict(model=MODEL,effort=EFFORT) for v in contexts),ident
        traces[ident]=contexts[0]
    assert set(traces)==wanted
    summary={}
    for stage in STAGES:
        selected=[b for group,b in successes if group==stage]
        failed=[read(p) for p in (ROOT/"batches"/stage).glob("*.attempt-*.json")]
        counts=Counter()
        for b in selected+failed:counts.update(b.get("usage",{}))
        summary[stage]=dict(batches=len(selected),failed_attempts=len(failed),solutions=sum(len(r["solutions"]) for r in selected),
                            recorded_usage=counts,attempt_seconds=sum(r["seconds"] for r in selected+failed),
                            failed_attempts_without_usage=sum(not r.get("usage") for r in failed))
        assert all(b["item_types"] and set(b["item_types"])<={"agent_message","reasoning"} for b in selected)
    save(ROOT/"provenance.json",dict(model=MODEL,effort=EFFORT,verified_sessions=traces,stages=summary))
    for stage,data in summary.items():print(stage,data)


if __name__=="__main__":
    audit()
