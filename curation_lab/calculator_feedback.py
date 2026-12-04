"""Verify what a calculator showed, independently of step usefulness."""

import ast
from fractions import Fraction
import operator
import re


_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
_RESULT = re.compile(r"-?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?")
_GROUPED = re.compile(r"(?<![0-9.])[0-9]{1,3}(?:,[0-9]{3})+(?![0-9,])")
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_PREFIX = "Calculator result: "
_SUFFIX = ". Continue."


def _compute(node, text):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(text, node)
        if literal and _NUMBER.fullmatch(literal):
            return Fraction(literal)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_compute(node.operand, text)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_compute(node.left, text), _compute(node.right, text))
    raise ValueError("unsupported calculator expression")


def verify_calculator_feedback(expression, feedback):
    """Classify rendered feedback using bounded exact rational arithmetic."""
    if feedback == "Calculator result withheld. Continue.":
        return {"status": "withheld", "visible_result": None, "exact_result": None}
    if not isinstance(feedback, str) or not feedback.startswith(_PREFIX) or not feedback.endswith(_SUFFIX):
        return {"status": "needs_review", "visible_result": None, "exact_result": None}
    visible = feedback[len(_PREFIX) : -len(_SUFFIX)]
    if not isinstance(expression, str) or not 0 < len(expression) <= 160 or len(visible) > 160:
        return {"status": "needs_review", "visible_result": None, "exact_result": None}
    text = _GROUPED.sub(lambda match: match[0].replace(",", ""), expression.strip())
    if not _RESULT.fullmatch(visible) or not re.fullmatch(r"[0-9 .()+*/-]+", text):
        return {"status": "needs_review", "visible_result": visible, "exact_result": None}
    try:
        exact = _compute(ast.parse(text, mode="eval").body, text)
        observed = Fraction(visible)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return {"status": "needs_review", "visible_result": visible, "exact_result": None}
    return {"status": "match" if exact == observed else "mismatch", "visible_result": visible, "exact_result": str(exact)}
