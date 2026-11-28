"""Evidence-gated review, shared by inference and offline replay."""
import re
from ..scoring import NUMBER, number, parse

INDEPENDENT = """Solve the word problem from scratch. Define the requested quantity and its units. Use equations or work backwards to compute it. Check that the result satisfies the original quantities. Show only the essential arithmetic. Put the answer on a separate last line, using digits with no units or trailing punctuation:
Final answer: <number>"""

ADJUDICATE = """Audit the following proposed solution against the question. Derive the requested quantity yourself. Check the units, each relationship and the arithmetic. Keep the original answer when it satisfies the question. If a specific error changes the final number, show the mistaken step and redo that calculation. If the original stopped before answering, finish the missing calculation. Give these four fields in order:
Error: <a specific mistake or missing result in the original, or none>
Check: <the calculation or relationship that resolves the disagreement>
Decision: KEEP or REVISE
Final answer: <your independently verified number>"""


def routed_number(reply):
    last, value, _ = parse(reply)
    if value is not None:
        return value
    match = re.fullmatch(r"(?:\*\*)?Final answer:\s*\$?(" + NUMBER + r")\.?\s*(?:\*\*)?", last.strip(), re.ASCII)
    return number(match[1]) if match else None


def needs_judge(b, r):
    original, candidate = routed_number(b), routed_number(r)
    return candidate is not None and candidate != original


def adjudication_messages(system, question, b):
    content = f"{ADJUDICATE}\n\nQuestion:\n{question}\n\nProposed solution:\n{b}"
    return [{"role":"system","content":system}, {"role":"user","content":content}]


def select(b, r, judge=None):
    candidate = routed_number(r)
    if candidate is None:
        return "B", "candidate_unparseable"
    if not needs_judge(b, r):
        return "B", "agreement"
    if judge is None:
        raise ValueError("A disputed answer needs a judge response")
    fields = re.fullmatch(r"Error:\s*(.*?)\s*\nCheck:\s*(.*?)\s*\nDecision:\s*(KEEP|REVISE)\s*\n(Final answer:[^\n]+)", judge.strip(), re.S)
    if not fields:
        return "B", "invalid_judgment"
    fault, check, decision, conclusion = fields.groups()
    if decision == "KEEP":
        return "B", "judge_kept"
    if any(re.match(r"^(?:none\b|n/a\b|unknown\b|no (?:error|mistake)\b)", field.strip(),re.I) or not field.strip() for field in (fault,check)):
        return "B", "missing_evidence"
    if routed_number(conclusion) != candidate:
        return "B", "unconfirmed_number"
    return "R", "confirmed_revision"
