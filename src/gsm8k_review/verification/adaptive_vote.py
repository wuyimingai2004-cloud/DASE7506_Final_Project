"""Route on numerical agreement and compare a short list of fixed alternatives."""
from collections import Counter

from .consensus import num

SAMPLES = ("S1", "S2", "S3")
FIVE = ("B", "R", *SAMPLES)


def winner(values, labels, minimum, fallback="B"):
    counts = Counter(values[k] for k in labels if values[k] is not None)
    most = counts.most_common(2)
    if not most or most[0][1] < minimum or (len(most) == 2 and most[1][1] == most[0][1]):
        return fallback
    return next(k for k in labels if values[k] == most[0][0])


def route(replies):
    values = {key: num(text) for key, text in replies.items()}
    agree = values["B"] is not None and values["B"] == values["R"]
    fixed = winner(values, FIVE, 2)
    gated_labels = ("B", "R") if agree else FIVE
    # Each record contains the chosen original reply and the completions the policy consumed.
    return {
        "initial": ("B", ("B",)),
        "sample_vote": (winner(values, SAMPLES, 2, "S1"), SAMPLES),
        "sample_guard": (winner(values, SAMPLES, 2), ("B", *SAMPLES)),
        "fixed": (fixed, FIVE),
        "adaptive": ("B" if agree else fixed, gated_labels),
        "strict": ("B" if agree else winner(values, FIVE, 3), gated_labels),
    }
