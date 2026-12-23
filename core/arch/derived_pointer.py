"""Derive a new read from a frozen pointer and another visible operand.

Only relative positions and immutable path definitions survive discovery.
The observed target is an inverse-search constraint, never a rule argument.
"""
from __future__ import annotations

from bisect import bisect_left, insort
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
    # A derived left operand reuses the enclosing path's raw read. Keeping
    # that anchor explicit preserves guards, trial traces and slot tests.
    primary: PointerPath | None = None

    def __post_init__(self):
        from .pointer_search import PointerPath

        validate_operators((self.op,))
        if type(self.reverse) is not bool:
            raise ValueError("expected a boolean direction")
        if self.primary is not None and (not isinstance(self.primary, PointerPath)
                                         or self.primary.formula is None or self.primary.link is not None):
            raise ValueError("expected a derived, self-contained primary path")
        if not (type(self.operand) is int and self.operand < 0) and not (
                isinstance(self.operand, PointerPath) and self.operand.link is None):
            raise ValueError("expected a negative position or a self-contained pointer")
        if formula_steps(self) > MAX_RULE_STEPS:
            raise ValueError("formula exceeds the rule step budget")


def child_paths(formula):
    """Direct dependencies in execution order, preserving repeated occurrences."""
    if formula is not None:
        if formula.primary is not None:
            yield formula.primary
        if type(formula.operand) is not int:
            yield formula.operand


def formula_depth(formula):
    if formula is None:
        return 0
    return 1 + max((formula_depth(p.formula) for p in child_paths(formula)), default=0)


def formula_steps(formula):
    """Bound total replay work as well as longest dependency depth."""
    if formula is None:
        return 0
    return 1 + sum(formula_steps(p.formula) for p in child_paths(formula))


def nested_operands(path):
    """Preorder makes each operand's lineage a contiguous subtree."""
    for child in child_paths(path.formula):
        yield child
        yield from nested_operands(child)


def formula_window(formula):
    """Include every nested anchor, guard and query operand."""
    if formula is None:
        return 0
    width = -formula.operand if type(formula.operand) is int else 0
    for operand in child_paths(formula):
        width = max(width, operand.query_width, -operand.query_offset, formula_window(operand.formula))
        for _, offset, _ in operand.guards:
            width = max(width, -offset)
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


def apply_formula(formula, value, snapshot, *, capture=None, substitute=None, frame=None):
    """Replay without inspecting the target or stored proposal-time values."""
    if formula is None:
        return value
    if formula.primary is not None:
        # The supplied raw slot may be a counterfactual in terminal_pool.
        # Never re-read the original slot or publish a hypothetical left value.
        value = apply_formula(formula.primary.formula, value, snapshot,
                              capture=capture, substitute=substitute, frame=frame)
        if value is None:
            return None
        if capture is not None:
            capture(formula.primary, value)
    logic = formula.op in _LOGIC
    value = _scalar(value, logic)
    if value is None:
        return None
    operand = formula.operand
    if type(operand) is int:
        if frame is not None and frame.query_roles:
            if -operand > frame.query_width:
                return None
            operand = snapshot.query_slot(frame, operand)
        if operand is None or -operand > len(snapshot.context):
            return None
        other = snapshot.context[operand]
    else:
        prediction = (snapshot.resolve(operand) if substitute is None else
                      snapshot.resolve(operand, substitute=substitute))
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


class _Values:
    """Index visible definitions by value. Every match still needs forward replay."""

    def __init__(self, logic, items=()):
        self.logic = logic
        self.items = []
        self.index = defaultdict(list)
        self.ordered = None
        for path, value in items:
            self.add(path, value)

    def add(self, path, value):
        if self.ordered is not None and value not in self.index:
            insort(self.ordered, value)
        item = (path, value)
        self.index[value].append(item)
        self.items.append(item)

    def matches(self, needed):
        if needed is None or len(needed) == 2 and self.logic:
            return self.items
        if not needed:
            return ()
        key, = needed
        if key in self.index:
            return self.index[key]
        if type(key) is float and isfinite(key):
            # Inverting floating point arithmetic can round to a neighbor.
            if self.ordered is None:
                self.ordered = sorted(self.index)
            pos = bisect_left(self.ordered, key)
            return (item for k in self.ordered[max(pos - 1, 0):pos + 1] for item in self.index[k])
        return ()


def _compose(snapshot, left, op, right, reverse):
    """Construct a replayable node without retaining either numerical input."""
    # New literal positions come from the raw forecast. An existing input
    # may be using a narrower frame; never persist a raw offset in it.
    if type(right) is int and left.query_roles and left.query_width != len(snapshot.context):
        slots = snapshot.query_slots(left.query_roles)
        i = bisect_left(slots, right)
        if i == len(slots) or slots[i] != right:
            return None
        right = i - len(slots)
    if left.formula and type(right) is not int and right.formula:
        # Reuse and forward growth can encounter the same pair in opposite
        # orders. Give both discoveries the same anchor and evidence identity.
        a = left.query_offset, left.offsets, left.guards, left.query_roles
        b = right.query_offset, right.offsets, right.guards, right.query_roles
        if a < b or (a == b and repr(left.formula) < repr(right.formula)):
            left, right = right, left
            if op in ("sub", "div"):
                reverse = not reverse
    primary = left if left.formula else None
    steps = 1 + formula_steps(left.formula)
    if type(right) is not int:
        steps += formula_steps(right.formula)
    if steps > MAX_RULE_STEPS:
        return None
    return replace(left, formula=PointerFormula(op, right, reverse, primary))


def _branch_search(snapshot, choices, raw, directions, target, depth, logic, spend, *, grow):
    """Join two derived operands. Grow new ones only for an unresolved demand.

    An inverse lookup against earlier terms avoids enumerating the Cartesian
    product of the two frontiers. Forward growth, lookups and extra matches
    all debit the same per-fact budget as the original chain search.
    """
    known = {p for p, _ in choices if type(p) is not int and p not in raw}
    previous = _Values(logic)

    def joins(path, value):
        if previous.items:
            for op, reverse in directions:
                if not spend("branch_lookups"):
                    return
                matches = previous.matches(_needs(op, target, value, reverse))
                for i, (other, rhs) in enumerate(matches):
                    if i and not spend("extra_matches"):
                        return
                    args = (rhs, value) if reverse else (value, rhs)
                    if _compute(op, *args) != target:
                        continue
                    result = _compose(snapshot, path, op, other, reverse)
                    if result is not None:
                        yield result
        previous.add(path, value)

    # Two already available concepts can meet even if recursive discovery
    # is disabled. A definition is indexed only once per observation.
    values = dict(choices)
    for p, value in values.items():
        if type(p) is not int and p.formula:
            if grow:
                previous.add(p, value)
            else:
                for result in joins(p, value):
                    yield result, frozenset()
    if not grow:
        return

    def new_nodes(root):
        for child in child_paths(root.formula):
            if child not in known:
                yield child
                yield from new_nodes(child)

    # Advance one layer at a time. Only self-contained pointers can anchor
    # a read. Scalar positions may still serve as the second input.
    levels = {p: 0 if type(p) is int else formula_depth(p.formula) for p in values}
    for level in range(1, depth):
        visible = [p for p in values if levels[p] < level]
        frontier = [p for p in visible if levels[p] == level - 1]
        if not frontier:
            continue
        order = {p: i for i, p in enumerate(visible)}
        found = False
        for op, reverse in directions:
            for left in visible:
                if type(left) is int:
                    continue
                for right in (visible if levels[left] == level - 1 else frontier):
                    if left == right:
                        continue
                    if type(right) is not int and (reverse or op not in ("sub", "div")):
                        # Pointer/pointer pairs already visit both orders.
                        if reverse or order[left] > order[right]:
                            continue
                    if not spend("branch_expansions"):
                        return
                    args = (values[right], values[left]) if reverse else (values[left], values[right])
                    value = _compute(op, *args)
                    if _scalar(value, logic) is None:
                        continue
                    node = _compose(snapshot, left, op, right, reverse)
                    if node is None or node in values:
                        continue
                    levels[node] = level
                    values[node] = value
                    for result in joins(node, value):
                        found = True
                        yield result, frozenset(new_nodes(result))
        if found:
            return


def derive(snapshot, demand, paths, verified, operators, budget, depth, *,
           recursive_subgoals=False, branch_composition=False, stats=None, fresh=None):
    """Meet inverse demands with a bounded index of already-visible operands.

    Charge one unit per inverse lookup, additional bucket match and parent
    join. All depths share that cap. Only complete formulas leave the search.
    fresh records a new prefix length for chains or the set of newly built
    definitions for a branch. It never grants independent voting rights.
    """
    logic = type(demand.actual) is bool
    target = _scalar(demand.actual, logic)
    ops = [op for op in validate_operators(operators) if (op in _LOGIC) == logic]
    if target is None or not ops or budget <= 0 or depth <= 0:
        return
    depth = min(depth, MAX_RULE_STEPS)
    choices = list(_operands(snapshot, verified, logic, depth, budget))
    if not choices and not recursive_subgoals:
        return

    def valid_reads():
        for trial in islice(paths, budget):
            p = trial.path
            if p is not None and p.formula is None:
                value = _scalar(trial.value, logic)
                if value is not None:
                    yield p, value

    reads = valid_reads()
    raw = set()
    if recursive_subgoals:
        # A new literal read can itself close a demand, even when the query
        # contains only keys. Keep previously supported operands first.
        reads = tuple(reads)
        supported = {p for p, _ in choices}
        for path, value in reads:
            if path.link is None and path not in supported and path not in raw:
                choices.append((path, value))
                raw.add(path)
    matches = _Values(logic, choices).matches

    remaining = budget

    def spend(kind):
        nonlocal remaining
        if not remaining:
            return False
        remaining -= 1
        if stats is not None:
            stats["derive_work"] += 1
            stats[kind] += 1
        return True

    directions = [(op, reverse) for op in ops
                  for reverse in ((False, True) if op in ("sub", "div") else (False,))]
    # Consecutive hard facts must not keep starving the same late operators.
    # The cursor is part of staged discovery state, so cancellation and
    # failed settlement cannot rotate it.
    exhausted = stats.get("derive_exhausted", 0) if stats is not None else 0

    def branches(root):
        if root:
            for path, value in reads:
                for op, reverse in directions:
                    yield path, value, op, reverse
        else:
            # Rotate across anchors before moving to the next operator.
            for op, reverse in directions:
                for path, value in reads:
                    if path.link is None:
                        yield path, value, op, reverse

    def solve(goals, levels):
        # Group equal subgoals. Try one operation across all requests before
        # the next, so an early failed branch cannot consume every lookup.
        pending = defaultdict(list)
        seen, solved = set(), set()
        root = levels == depth
        for primary, value, op, reverse in branches(root):
            for goal in goals:
                if not spend("root_lookups" if root else "subgoal_lookups"):
                    return
                needed = _needs(op, goal, value, reverse)
                for i, (operand, other) in enumerate(matches(needed)):
                    if i and not spend("extra_matches"):
                        return
                    if operand == primary or (type(operand) is not int and
                                              formula_depth(operand.formula) >= levels):
                        continue
                    args = (other, value) if reverse else (value, other)
                    actual = _compute(op, *args)
                    if actual != goal:
                        continue
                    pair = (operand, primary) if reverse else (primary, operand)
                    key = op, pair if op in ("sub", "div") else frozenset(pair)
                    if key not in seen:
                        seen.add(key)
                        path = _compose(snapshot, primary, op, operand, reverse)
                        if path is None:
                            continue
                        solved.add(goal)
                        yield goal, path, actual, int(operand in raw)
                if recursive_subgoals and levels > 1 and needed and len(needed) == 1:
                    wanted = _scalar(next(iter(needed)), logic)
                    if wanted is not None and wanted != goal:
                        pending[wanted].append((goal, primary, value, op, reverse))
                if not remaining:
                    return

        # Prefer a direct explanation, then try supported pairs before
        # expanding inverse subgoals. The iterator is shared with the turn
        # that starts at reuse, so no lookup is charged twice.
        if root and not solved:
            for path, built in reusable:
                solved.add(target)
                yield target, path, target, built

        # Keep all shallow alternatives. Only spend another level on unmet
        # goals, and stop when every requested result has an explanation.
        if not pending or len(solved) == len(goals):
            return
        if solved:
            pending = {k: [edge for edge in edges if edge[0] not in solved]
                       for k, edges in pending.items()}
            pending = {k: edges for k, edges in pending.items() if edges}
        for wanted, child, other, count in solve(pending, levels - 1):
            for goal, primary, value, op, reverse in pending[wanted]:
                if not spend("subgoal_joins"):
                    return
                args = (other, value) if reverse else (value, other)
                actual = _compute(op, *args)
                if actual == goal:
                    path = _compose(snapshot, primary, op, child, reverse)
                    if path is None:
                        continue
                    solved.add(goal)
                    yield goal, path, actual, count + 1
                if not remaining:
                    return
            if len(solved) == len(goals):
                return

    def chains():
        for _, path, _, count in solve((target,), depth):
            yield path, count

    # Give each strategy a turn with the full cap after unsuccessful facts.
    # A permanent quota can make a rule just beyond that quota unreachable.
    strategies = ["chain"]
    if branch_composition and depth >= 2:
        if sum(type(p) is not int and p.formula is not None for p, _ in choices) >= 2:
            strategies.append("reuse")
        if recursive_subgoals:
            strategies.append("grow")
    if recursive_subgoals or len(strategies) > 1:
        # Reset strategy priority after a hit, but keep rotating operators.
        # A single lucky candidate must not starve other explanations.
        start = stats.get("branch_retry", 0) % len(strategies) if stats is not None else 0
        offset = (exhausted // len(strategies)) % len(directions)
        directions = directions[offset:] + directions[:offset]
        strategies = strategies[start:] + strategies[:start]
    reusable = (_branch_search(snapshot, choices, raw, directions, target, depth, logic, spend, grow=False)
                if "reuse" in strategies else iter(()))
    emitted = set()
    for strategy in strategies:
        if strategy == "chain":
            results = chains()
        elif strategy == "reuse":
            results = reusable
        else:
            results = _branch_search(snapshot, choices, raw, directions, target, depth, logic, spend, grow=True)
        for path, built in results:
            if path in emitted:
                continue
            emitted.add(path)
            if built and fresh is not None:
                fresh[path] = built
            if stats is not None:
                # An old failed search must not permanently put forward
                # growth ahead of simpler explanations on later demands.
                if branch_composition:
                    stats.pop("branch_retry", None)
                if isinstance(built, frozenset):
                    stats["branch_built" if built else "branch_reused"] += 1
                elif built:
                    stats["subgoal_formulas"] += 1
            yield path
        if emitted or not remaining:
            break
    if (recursive_subgoals or len(strategies) > 1) and not emitted and not remaining and stats is not None:
        stats["derive_exhausted"] += 1
        if branch_composition:
            stats["branch_retry"] += 1
