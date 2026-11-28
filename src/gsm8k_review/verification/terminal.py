"""Read explicit terminal math formatting for routing, using only the response text."""
import re
from ..scoring import NUMBER
from .policy import routed_number, needs_judge, select


def canonical(reply):
    value=routed_number(reply)
    if value is not None:
        return "Final answer: "+str(value)
    patterns=[
        r"\\boxed\{\s*("+NUMBER+r")\s*\}\s*(?:\\\]|\\\)|\$\$?)?\s*\.?$",
        r"\\\[\s*("+NUMBER+r")\s*\\\]\s*\.?$",
        r"(?:^|\n)\s*("+NUMBER+r")\s*$",
        r"(?i)\bfinal answer:\s*\**\s*\$?("+NUMBER+r")\s*(?:\*\*)?\.?$",
    ]
    for pattern in patterns:
        match=re.search(pattern,reply.strip(),re.ASCII)
        if match:
            return "Final answer: "+match[1]
    return reply


def compare(b,r):
    return needs_judge(canonical(b),canonical(r))


def decide(b,r,j):
    return select(canonical(b),canonical(r),j)
