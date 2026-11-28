"""Scoring rules and matched-pair uncertainty for the GSM8K review experiment."""
import math
import re
from decimal import Decimal
from statistics import NormalDist

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
STRICT = re.compile(r"Final answer: (" + NUMBER + r")", re.ASCII)


def number(text):
    return Decimal(text.replace(",", ""))


def parse(reply):
    lines = [line for line in reply.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    strict = STRICT.fullmatch(last)
    return last, number(strict[1]) if strict else None, len(lines)


def wilson(k, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    width = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0, mid - width), min(1, mid + width)


def paired_counts(a, b, c, d):
    n = a+b+c+d
    before, after = a+b, a+c
    delta = (c-b)/n
    p, q = after/n, before/n
    lp, up = wilson(after, n)
    lq, uq = wilson(before, n)
    determinant = a*d-b*c
    product = after*(n-after)*before*(n-before)
    adjusted = max(0, determinant-n/2) if determinant >= 0 else determinant
    rho = adjusted / math.sqrt(product) if product else 0

    def width(x, y):
        return math.sqrt(max(0, x*x + y*y - 2*rho*x*y))

    low = max(-1, delta-width(p-lp, uq-q))
    high = min(1, delta+width(up-p, q-lq))
    return dict(n=n, kept_correct=a, broke=b, repaired=c, kept_wrong=d,
                delta_pp=100*delta, lower_pp=100*low, upper_pp=100*high,
                repair_rate=c/(c+d) if c+d else None, repair_ci=wilson(c,c+d),
                damage_rate=b/(a+b) if a+b else None, damage_ci=wilson(b,a+b))


def check_examples():
    for text, expected in [("Final answer: +1,200.00", 1200), ("Final answer: 3",3),
                           ("Final answer: 12 dollars", None), ("Final answer: 12 or 13", None),
                           ("Final answer: 1,20", None), ("", None)]:
        assert parse(text)[1] == expected
    # Published lumen example, first measurement minus second.
    example = paired_counts(1,7,1,12)
    assert abs(example["lower_pp"] + 50.69202) < 1e-4
    assert abs(example["upper_pp"] + 2.555912) < 1e-4
    for counts in [(10,0,0,0),(0,0,10,0),(0,10,0,0)]:
        result = paired_counts(*counts)
        assert result["lower_pp"] <= result["delta_pp"] <= result["upper_pp"]
