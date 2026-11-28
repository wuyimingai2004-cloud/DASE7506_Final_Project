"""Select an incumbent and rival without labels, then read a question-grounded verdict."""
import hashlib
import re
from collections import Counter

from .adaptive_vote import FIVE, winner
from .consensus import decide, num

SYSTEM = "You are a careful arithmetic word-problem referee."
INSTRUCTION = """Compare the two proposed solutions with the ORIGINAL QUESTION. The two proposals have equal status. Locate the earliest difference in the meaning of a quantity, relationship, unit, or arithmetic step that changes the result. Ignore differences in notation or ordering of equivalent steps. Quote a short exact passage from the question that bears on the disputed interpretation. Check that step independently using the quantities in the question, then check which proposal answers what was asked. If the question and your check do not support exactly one proposal, choose UNSURE. Use four lines:
Difference: <state the conflicting claims at the earliest material step>
Quote: <copy exact words from the original question>
Check: <show a concrete calculation or substitution for that step>
Choice: A, B, or UNSURE
For the last line write only Choice: followed by one of A, B, UNSURE."""


def need_samples(replies):
    b, r = num(replies["B"]), num(replies["R"])
    return b is None or b != r


def need_sixth(replies):
    if decide(replies["B"], replies["R"])[0] is not None:
        return False
    counts = Counter(n for k in FIVE if (n := num(replies[k])) is not None)
    top = counts.most_common(2)
    return not top or top[0][1] < 2 or (len(top) == 2 and top[0][1] == top[1][1])


def baseline_keys(replies):
    keys = ("B", "R")
    if not need_samples(replies):
        return "B", keys
    values = {k:num(replies[k]) for k in FIVE}
    incumbent = winner(values, FIVE, 2)
    if not need_sixth(replies):
        return incumbent, FIVE
    values["V"] = num(replies["V"])
    keys = FIVE + ("V",)
    return winner(values, keys, 2, incumbent), keys


def prepare_pair(ident, replies):
    incumbent, keys = baseline_keys(replies)
    values = {k:num(replies[k]) for k in keys}
    counts = Counter(v for v in values.values() if v is not None)
    rivals = [k for k in keys if values[k] is not None and values[k] != values[incumbent]]
    if not rivals:
        return dict(incumbent=incumbent, used=list(keys), order=[], close=False)
    rival = max(rivals, key=lambda k:counts[values[k]])
    order = [incumbent, rival]
    if hashlib.sha256(("7512/"+ident).encode()).digest()[0] & 1:
        order.reverse()
    return dict(incumbent=incumbent, used=list(keys), order=order,
                close=abs(counts[values[incumbent]]-counts[values[rival]]) <= 1)


def messages(question, pair, replies):
    a,b=pair["order"]
    user=f"{INSTRUCTION}\n\nORIGINAL QUESTION:\n{question}\n\nPROPOSAL A:\n{replies[a]}\n\nPROPOSAL B:\n{replies[b]}"
    return [dict(role="system",content=SYSTEM),dict(role="user",content=user)]


def verdict(question, pair, response):
    incumbent=pair["incumbent"]
    if not pair["order"]:
        return incumbent, "no_rival"
    pattern=(r"\s*Difference:\s*(?P<diff>.+?)\s*\n\s*Quote:\s*(?P<quote>.+?)\s*"
             r"\n\s*Check:\s*(?P<check>.+?)\s*\n\s*Choice:\s*(?P<label>A|B|UNSURE)[.]?\s*")
    match=re.fullmatch(pattern,response,flags=re.S|re.I)
    if match is None:
        return incumbent, "invalid_format"
    if match["label"].upper()=="UNSURE":
        return incumbent, "unsure"
    quote=match["quote"].strip(" \t\n\"'“”‘’").strip()
    norm=lambda s:" ".join(s.casefold().split())
    if not quote or norm(quote) not in norm(question):
        return incumbent, "unmatched_quote"
    if any(norm(match[k]) in ("none","n/a","unsure","unknown","-") for k in ("diff","check")):
        return incumbent,"missing_evidence"
    chosen=pair["order"][0 if match["label"].upper()=="A" else 1]
    return chosen, "endorsed" if chosen==incumbent else "switched"
