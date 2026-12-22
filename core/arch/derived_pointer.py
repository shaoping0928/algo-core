"""Derive a new read from a frozen pointer and another visible operand.

Only relative positions and immutable path definitions survive discovery.
The observed target is an inverse-search constraint, never a rule argument.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import islice
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING

from .rule_budget import MAX_RULE_STEPS

if TYPE_CHECKING:
    from .pointer_search import PointerPath


_LOGIC = ("and", "or", "xor")
_ARITHMETIC = ("add", "sub", "mul", "div")


def validate_operators(operators):
    if (not isinstance(operators, tuple)
            or any(type(op) is not str or op not in _LOGIC + _ARITHMETIC for op in operators)
            or len(set(operators)) != len(operators)):
        raise ValueError("expected a tuple of distinct supported binary operators")
    return operators


@dataclass(frozen=True)
class PointerFormula:
    op: str
    operand: int | PointerPath
    reverse: bool = False

    def __post_init__(self):
        from .pointer_search import PointerPath

        validate_operators((self.op,))
        if type(self.reverse) is not bool:
            raise ValueError("expected a boolean direction")
        if type(self.operand) is int and self.operand < 0:
            return
        if not isinstance(self.operand, PointerPath) or self.operand.link is not None:
            raise ValueError("expected a negative position or a self-contained pointer")
        if formula_depth(self) > MAX_RULE_STEPS:
            raise ValueError("formula exceeds the rule step budget")


def formula_depth(formula):
    depth = 0
    while formula is not None:
        depth += 1
        if type(formula.operand) is int:
            break
        formula = formula.operand.formula
    return depth


def nested_operands(path):
    """Walk the immutable operand definitions, nearest dependency first."""
    while path.formula is not None and type(path.formula.operand) is not int:
        path = path.formula.operand
        yield path


def formula_window(formula):
    """Include every nested anchor, guard and query operand."""
    width = 0
    while formula is not None:
        operand = formula.operand
        if type(operand) is int:
            return max(width, -operand)
        width = max(width, -operand.query_offset)
        for _, offset, _ in operand.guards:
            width = max(width, -offset)
        formula = operand.formula
    return width


def _scalar(value, logic):
    if logic:
        return value if type(value) is bool else None
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        # Widen fixed-width integral inputs before operating to avoid wraparound.
        value = int(value) if isinstance(value, Integral) else float(value)
        return value if isfinite(value) else None
    except (ArithmeticError, ValueError):
        return None


def _compute(op, left, right):
    from .residual_search import _apply

    try:
        return _apply(op, (left, right), {})
    except ArithmeticError:
        return None


def apply_formula(formula, value, snapshot):
    """Replay without inspecting the target or stored proposal-time values."""
    if formula is None:
        return value
    logic = formula.op in _LOGIC
    value = _scalar(value, logic)
    if value is None:
        return None
    operand = formula.operand
    if type(operand) is int:
        if -operand > len(snapshot.context):
            return None
        other = snapshot.context[operand]
    else:
        prediction = snapshot.resolve(operand)
        if prediction is None:
            return None
        other = prediction.value
    other = _scalar(other, logic)
    if other is None:
        return None
    if formula.reverse:
        value, other = other, value
    return _compute(formula.op, value, other)


def _needs(op, target, primary, reverse):
    """Invert for the second operand given the resolved primary value."""
    from .residual_search import _required

    try:
        if not reverse and op in ("sub", "div"):
            # p - x = t  -> x + t = p.  p / x = t -> x * t = p.
            return _required("add" if op == "sub" else "mul", primary, target, {})
        return _required(op, target, primary, {})
    except ArithmeticError:
        return set()


def _operands(snapshot, verified, logic, depth, budget):
    # Prefer definitions supported on later facts over raw position aliases.
    for trial in islice(verified, budget):
        child = trial.path
        if child is None or child.link is not None or formula_depth(child.formula) >= depth:
            continue
        value = _scalar(trial.value, logic)
        if value is not None:
            yield child, value
    for pos in range(-1, -min(len(snapshot.context), budget) - 1, -1):
        value = _scalar(snapshot.context[pos], logic)
        if value is not None:
            yield pos, value


def derive(snapshot, demand, paths, verified, operators, budget, depth):
    """Meet inverse demands with a bounded index of already-visible operands.

    Charge one unit per inverse lookup and per additional match in a bucket.
    A repeated value or an unconstrained inverse cannot bypass the cap.
    """
    logic = type(demand.actual) is bool
    target = _scalar(demand.actual, logic)
    ops = [op for op in validate_operators(operators) if (op in _LOGIC) == logic]
    if target is None or not ops or budget <= 0 or depth <= 0:
        return
    choices = list(_operands(snapshot, verified, logic, min(depth, MAX_RULE_STEPS), budget))
    if not choices:
        return
    index = defaultdict(list)
    for operand, other in choices:
        index[other].append((operand, other))
    ordered = None

    def matches(needed):
        nonlocal ordered
        if needed is None or len(needed) == 2 and logic:
            return choices  # zero product or both truth values are possible
        if not needed:
            return ()
        key, = needed
        if key in index:
            return index[key]
        if type(key) is float and isfinite(key):
            # Inverse arithmetic can round. Try adjacent values, but require
            # an exact forward replay with the actual operand in every case.
            if ordered is None:
                ordered = sorted(index)
            pos = bisect_left(ordered, key)
            return (item for k in ordered[max(pos - 1, 0):pos + 1] for item in index[k])
        return ()

    seen = set()
    remaining = budget
    for trial in islice(paths, budget):
        primary = trial.path
        if primary is None or primary.formula is not None:
            continue
        value = _scalar(trial.value, logic)
        if value is None:
            continue
        for op in ops:
            for reverse in ((False, True) if op in ("sub", "div") else (False,)):
                if not remaining:
                    return
                remaining -= 1
                needed = _needs(op, target, value, reverse)
                for i, (operand, other) in enumerate(matches(needed)):
                    if i:
                        if not remaining:
                            return
                        remaining -= 1
                    if operand == primary:
                        continue
                    args = (other, value) if reverse else (value, other)
                    if _compute(op, *args) != target:
                        continue
                    pair = (operand, primary) if reverse else (primary, operand)
                    key = op, pair if op in ("sub", "div") else frozenset(pair)
                    if key not in seen:
                        seen.add(key)
                        yield replace(primary, formula=PointerFormula(op, operand, reverse))
        if not remaining:
            return
