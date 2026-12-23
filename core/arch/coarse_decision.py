"""A cheap, abstaining answer for one downstream question.

Each tree is frozen before its first validation observation. A leaf must be
pure both in the fitting block and on later feedback. It never gains credit
from read-only queries or the output of another predictor.
"""
from collections import Counter, deque
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np


def _scalar(value, *, label=False):
    if type(value) in (int, bool, str):
        return value
    if not label and type(value) is float and isfinite(value):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Integral):
        return int(value)
    if not label and isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError("non-finite real input") from exc
        if isfinite(number):
            return number
    raise ValueError("expected a discrete label" if label else "expected a finite scalar input")


def _schema(context):
    return tuple(Real if type(x) in (int, float) else type(x) for x in context)


@dataclass
class _Leaf:
    label: tuple  # (type, value) keeps True distinct from 1
    hits: int = 0
    rejected: bool = False
    confirmed: int = 0


@dataclass(frozen=True)
class _Split:
    index: int
    pivot: object
    numeric: bool
    left: object
    right: object


def _midpoint(a, b):
    try:
        mid = a / 2 + b / 2
    except OverflowError:
        return a
    # Preserve the partition even for adjacent floats and wide integers.
    return mid if a <= mid < b else a


def _cuts(rows, index, numeric, counts):
    """Scan each distinct value once, maintaining squared class counts."""
    groups = {}
    for x, label in rows:
        groups.setdefault(x[index], []).append(label)
    keys = sorted(groups) if numeric else list(groups)
    total = sum(n*n for n in counts.values())
    for i, value in enumerate(keys):
        # Real cuts extend the previous prefix. Categorical cuts are equalities.
        if i == 0 or not numeric:
            seen = {}
            left, right, size = 0, total, 0
        for label in groups[value]:
            n = seen.get(label, 0)
            left += 2*n + 1
            right -= 2*(counts[label] - n) - 1
            seen[label] = n + 1
            size += 1
        if size < len(rows):
            pivot = _midpoint(value, keys[i+1]) if numeric else value
            yield pivot, size, left / size + right / (len(rows) - size)


def _left(value, pivot, numeric):
    return value <= pivot if numeric else value == pivot


def _close_block(node, minimum):
    """Each branch needs its own evidence in each disjoint time block."""
    if isinstance(node, _Split):
        _close_block(node.left, minimum)
        _close_block(node.right, minimum)
    elif node is not None:
        if node.hits < minimum:
            node.rejected = True
        elif not node.rejected:
            node.confirmed += 1
        node.hits = 0


def _fit(rows, schema, minimum, depth=2):
    if len(rows) < minimum:
        return None
    counts = Counter(label for _, label in rows)
    if len(counts) == 1:
        return _Leaf(next(iter(counts)))
    if not depth:
        return None

    # Maximize size-weighted child purity (equivalently minimize Gini).
    # Keep ties deterministic. A zero-gain first cut may enable a second.
    best = None
    for index, kind in enumerate(schema):
        for pivot, size, score in _cuts(rows, index, kind is Real, counts):
            if max(size, len(rows) - size) < minimum:
                continue
            if best is None or score > best[0]:
                best = score, index, pivot
    if best is None:
        return None
    _, index, pivot = best
    left, right = [], []
    for row in rows:
        branch = left if _left(row[0][index], pivot, schema[index] is Real) else right
        branch.append(row)
    a = _fit(left, schema, minimum, depth-1)
    b = _fit(right, schema, minimum, depth-1)
    if a is None and b is None:
        return None
    return _Split(index, pivot, schema[index] is Real, a, b)


@dataclass(frozen=True)
class _Tree:
    root: object
    categories: tuple

    def leaf(self, context):
        # A categorical "other" branch covers known alternatives only.
        if self.categories and any(context[i] not in values for i, values in self.categories):
            return None
        node = self.root
        while isinstance(node, _Split):
            node = node.left if _left(context[node.index], node.pivot, node.numeric) else node.right
        return node


class CoarseDecision:
    """Learn a discrete answer or abstain. Use one instance per question.

    Inputs are fixed-schema tuples of booleans, strings and finite real
    numbers. Labels are booleans, strings or integers. NumPy scalars are
    converted to Python equivalents. None is reserved for abstention.

    Fit one depth-two tree per half-window of facts. Keep a generation
    during validation and one further block in which to use it.
    A single contradictory observation permanently disables the affected
    leaf in that generation. A new generation must earn fresh evidence.
    """

    def __init__(self, window=64, min_support=8, *, validation_blocks=1):
        if (type(window) is not int or type(min_support) is not int
                or min_support < 1 or window < 2 * min_support):
            raise ValueError("need positive integer support and at least two support blocks")
        if type(validation_blocks) is not int or validation_blocks not in (1, 2):
            raise ValueError("expected one or two validation blocks")
        self.validation_blocks = validation_blocks
        self.window = window
        self.min_support = min_support
        self._schema = None
        self._block = []
        self._trees = deque(maxlen=validation_blocks + 1)

    def _context(self, context):
        if not isinstance(context, tuple):
            raise ValueError("context must be a tuple")
        values = tuple(_scalar(x) for x in context)
        if self._schema is not None and _schema(values) != self._schema:
            raise ValueError("context width and scalar kinds must remain stable")
        return values

    def validate(self, context, actual):
        """Read-only preflight for callers settling several questions together."""
        self._context(context)
        _scalar(actual, label=True)

    def predict(self, context):
        """Return an independently confirmed conclusion or None, without updates."""
        if not self._trees:
            return None
        try:
            values = self._context(context)
        except ValueError:
            return None
        answer = None
        for tree in self._trees:
            leaf = tree.leaf(values)
            if leaf is None or leaf.rejected:
                continue
            if (leaf.confirmed >= self.validation_blocks
                    or (self.validation_blocks == 1 and leaf.hits >= self.min_support)):
                if answer is not None and answer != leaf.label:
                    return None
                answer = leaf.label
        return answer[1] if answer is not None else None

    def observe(self, context, actual):
        """Record one real outcome. It cannot validate any cut it helped fit."""
        values = self._context(context)
        outcome = _scalar(actual, label=True)
        label = type(outcome), outcome
        if self._schema is None:
            self._schema = _schema(values)
        for tree in self._trees:
            leaf = tree.leaf(values)
            if leaf is not None and not leaf.rejected:
                if leaf.label == label:
                    leaf.hits += 1
                else:
                    leaf.rejected = True
        self._block.append((values, label))
        if len(self._block) == self.window // 2:
            for tree in self._trees:
                _close_block(tree.root, self.min_support)
            root = _fit(self._block, self._schema, self.min_support)
            categories = tuple((i, frozenset(x[i] for x, _ in self._block))
                               for i, kind in enumerate(self._schema) if kind is not Real)
            self._trees.append(_Tree(root, categories))
            self._block.clear()
