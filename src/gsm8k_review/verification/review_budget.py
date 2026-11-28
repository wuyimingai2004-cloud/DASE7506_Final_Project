"""Label-free budget allocation and outcome-preserving stopping rules."""
import hashlib
from collections import Counter

from .adaptive_vote import FIVE, SAMPLES, winner


def short_vote(values, labels, fallback):
    """Stop only if even all remaining votes cannot erase the leader's advantage."""
    for length in range(2, len(labels)):
        used = labels[:length]
        counts = Counter(values[k] for k in used if values[k] is not None)
        top = counts.most_common(2)
        if not top:
            continue
        lead = top[0][1]
        runner_up = top[1][1] if len(top)>1 else 0
        if lead >= 2 and lead > runner_up + len(labels) - length:
            return winner(values,used,2,fallback), used
    return winner(values,labels,2,fallback), labels


def allocate(items, blind_order=False):
    """Start with every initial answer. Reserve four slots before reviewing any item."""
    if blind_order:
        order = sorted(items,key=lambda i:hashlib.sha256(("7510/"+i).encode()).digest())
    else:
        order = sorted(items,key=lambda i:(items[i]["readable"],-items[i]["initial_tokens"],i))
    remaining = len(items)//2
    out = {i:("B",("B",)) for i in items}
    for ident in order:
        if remaining < 4:
            break
        src, labels = items[ident]["adaptive"]
        out[ident] = src,labels
        remaining -= len(labels)-1
    return out


def plans(items):
    ranked, blind = allocate(items), allocate(items,blind_order=True)
    for i,x in items.items():
        yield i, {"budget":ranked[i],"random_budget":blind[i],
                  "early_three":short_vote(x["values"],SAMPLES,"S1"),
                  "early_five":short_vote(x["values"],FIVE,"B")}
