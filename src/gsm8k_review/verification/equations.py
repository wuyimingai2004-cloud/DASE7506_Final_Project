"""Interpret the arithmetic part of a model-produced quantity worksheet."""
import ast
import math
import operator
import re
from fractions import Fraction

PROMPT = """Solve this word problem by translating its quantity relationships into a small arithmetic worksheet. First write one short line 'Target: ...' naming the requested quantity and unit. For each needed relationship write a brief comment starting with #, then an assignment to a meaningful name. Work backwards if necessary. Make explicit any shares, comparison bases, rate denominators and units needed for this question. End with an assignment to answer. Use ordinary numbers without thousands separators, earlier variable names, parentheses, + - * / // % **, or ceil(x), floor(x), abs(x), min(x,y), max(x,y). Express 15 percent as 15/100. A calculator will execute the assignments. Do not print or hand-evaluate intermediate values.

Define every name before using it. For reverse problems, rearrange the relation on paper and assign the resulting arithmetic directly. Avoid loops and symbolic unknowns. Use round(x) only when nearest-integer rounding is requested (half away from zero). Your last assignment is the result that will be submitted. Name it answer.

Example of the output format for a different problem:
Target: cost per notebook in dollars
# A pack contains six notebooks and costs eighteen dollars.
notebooks = 6
pack_cost = 18
answer = pack_cost / notebooks"""

OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
def nearest_integer(value):
    return math.floor(value + Fraction(1, 2)) if value >= 0 else math.ceil(value - Fraction(1, 2))


FUNCTIONS = {"ceil": math.ceil, "floor": math.floor, "round": nearest_integer, "abs": abs, "min": min, "max": max}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


def expression(node, source, names):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(source, node)
        if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", literal):
            raise ValueError("invalid literal")
        value = Fraction(literal)
    elif isinstance(node, ast.Name) and node.id in names:
        value = names[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = expression(node.operand, source, names)
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        left = expression(node.left, source, names)
        right = expression(node.right, source, names)
        if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right) > 12):
            raise ValueError("exponent outside supported range")
        value = OPERATIONS[type(node.op)](left, right)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
        args = [expression(x, source, names) for x in node.args]
        expected = len(args) >= 2 if node.func.id in ("min", "max") else len(args) == 1
        if not expected or node.keywords:
            raise ValueError("invalid function arguments")
        value = FUNCTIONS[node.func.id](*args)
    else:
        raise ValueError("unsupported arithmetic element")
    value = Fraction(value)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
        raise ValueError("arithmetic limit")
    return value


def calculate(reply, stop="stop"):
    """Return the exact rational answer, or a diagnostic for an unusable worksheet."""
    names = {}
    try:
        for raw in reply.splitlines():
            line = raw.strip()
            if not line or line.startswith(("#", "Target:", "\x60\x60\x60")):
                continue
            if "answer" in names:
                raise ValueError("text after final assignment")
            name, separator, rhs = line.partition("=")
            name = name.strip()
            if not separator or not NAME.fullmatch(name) or name in names or name in FUNCTIONS:
                raise ValueError("invalid or repeated assignment")
            source = rhs.partition("#")[0].strip()
            if len(source) > 384 or len(names) >= 48:
                raise ValueError("worksheet too large")
            tree = ast.parse(source, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 96:
                raise ValueError("expression too large")
            names[name] = expression(tree.body, source, names)
        if "answer" in names:
            return str(names["answer"]), None
        if names and stop == "stop":
            return str(names[next(reversed(names))]), None
        raise ValueError("no completed final assignment")
    except (ValueError, SyntaxError, ArithmeticError, RecursionError) as exc:
        return None, str(exc).splitlines()[0][:160]
