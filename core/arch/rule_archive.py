"""Bounded, per-target memory of validated expressions, without live credit."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .rule_numeric import numeric_values


def _kind(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        return Real
    return type(value)


def _slots(expr):
    if isinstance(expr, str) and expr.startswith("x"):
        yield expr
    elif isinstance(expr, tuple):
        for arg in expr[1:]:
            yield from _slots(arg)


def _arithmetic(expr):
    return not isinstance(expr, tuple) or (
        expr[0] in ("copy", "add", "sub", "mul") and all(_arithmetic(a) for a in expr[1:]))


def _substitute(expr, old, new):
    if isinstance(expr, tuple):
        return (expr[0], *(_substitute(a, old, new) for a in expr[1:]))
    return new if expr == old else expr


def _values(terms, rows, evaluate):
    """Batch ordinary float traces, keeping scalar semantics on other types."""
    slots = {k for term in terms for k in _slots(term)}
    data = {int(k[1:]): [r.inputs[k] for r in rows] for k in slots}
    baseline = [r.baseline for r in rows]
    if all(type(v) is float for col in (*data.values(), baseline) for v in col):
        columns = {i: np.asarray(col) for i, col in data.items()}
        background = np.asarray(baseline)
        with np.errstate(all="ignore"):
            return np.stack([np.broadcast_to(numeric_values(t, columns, background),
                                             background.shape) for t in terms])
    return np.asarray([[evaluate(term, row) for row in rows] for term in terms], dtype=float)


@dataclass(frozen=True)
class StoredExpression:
    source: tuple
    stored_step: int
    revision: int
    term: tuple
    slots: tuple
    output: type
    source_target: int | None = None
    source_frame: int | None = None

    def trace(self, mode, revision, binding=None):
        record = dict(source=self.source, stored_step=self.stored_step,
                      stored_revision=self.revision, revision=revision,
                      mode=mode, binding=binding)
        if self.source_target is not None:
            record["source_target"] = self.source_target
        if self.source_frame is not None:
            record["source_frame"] = self.source_frame
        return record


class RuleArchive:
    """Only syntax survives retirement. All lookups are proposal-time reads."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.revision = 0
        self.entries = {}

    def remember(self, rule, term, step, fact):
        slots = tuple((k, _kind(fact.inputs[k])) for k in dict.fromkeys(_slots(term)))
        self.entries.pop(term, None)
        self.entries[term] = StoredExpression((rule.rule_id, rule.version), step,
                                              self.revision, term, slots, _kind(fact.actual))
        if len(self.entries) > self.capacity:
            del self.entries[next(iter(self.entries))]

    def compatible(self, rows, unavailable):
        """Never read a slot as a different kind after a schema change."""
        output = _kind(rows[-1].actual)
        kinds = {}
        for term in reversed(self.entries):
            item = self.entries[term]
            if term in unavailable or item.output is not output:
                continue
            for key, expected in item.slots:
                if key not in kinds:
                    kinds[key] = {_kind(row.inputs.get(key)) for row in rows}
                if kinds[key] != {expected}:
                    break
            else:
                yield item

    def adaptation(self, items, rows, columns, width, turn, evaluate):
        """Fit one edit to the new demand. The caller rechecks the full term.

        Limit input replacements independently of the number of possible
        bindings. Compare only against current raw operands, never a product
        of two arbitrarily large banks of formulas.
        """
        pool = [s for s in items if s.output is Real and _arithmetic(s.term)
                and all(kind is Real for _, kind in s.slots)]
        keys = [k for k, col in columns.items()
                if isinstance(k, str) and all(_kind(v) is Real for v in col)]
        if not pool or not keys:
            return None

        # Always check original bindings. Rotate through one-slot edits of
        # nested expressions without renaming constants or the background.
        candidates = {item.term: (item, None) for item in pool}
        edits = [(s, k, key) for s in pool if any(isinstance(a, tuple) for a in s.term[1:])
                 for k, _ in s.slots for key in keys if k != key]
        limit = min(8*width, len(edits))
        for i in range(limit):
            item, old, new = edits[(turn*limit+i) % len(edits)]
            term = _substitute(item.term, old, new)
            if term not in self.entries:
                candidates.setdefault(term, (item, (old, new)))

        terms = list(candidates)
        z = _values(terms, rows, evaluate)
        x = np.asarray([columns[k] for k in keys], dtype=float)
        y = np.asarray([r.actual for r in rows], dtype=float)
        # Run a cheap numeric screen on the settled block. Neither this fit
        # nor its error can give a version credit.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            center = z - z.mean(axis=1, keepdims=True)
            norm = np.sum(center * center, axis=1)
            slope = np.divide(center @ (y-y.mean()), norm, out=np.zeros(len(z)), where=norm > 1e-15)
            offset = y.mean() - slope*z.mean(axis=1)
            u, v = z[:, None, :], x[None, :, :]
            losses = np.column_stack([
                np.sum((y-z)**2, axis=1),
                np.sum((y-offset[:, None]-slope[:, None]*z)**2, axis=1),
                *(np.sum((y-pred)**2, axis=2) for pred in (u+v, u-v, v-u, u*v)),
            ])
        losses[~np.isfinite(losses)] = np.inf
        i, j = np.unravel_index(losses.argmin(), losses.shape)
        if not np.isfinite(losses[i, j]):
            return None
        term = terms[i]
        item, binding = candidates[term]
        if j == 0:
            if binding is None:
                return None  # Direct recall was already considered.
            mode = "rebind"
        elif j == 1:
            mode = "affine"
            term = ("add", float(offset[i]), ("mul", float(slope[i]), term))
        else:
            mode = "compose"
            op, col = divmod(j-2, len(keys))
            key = keys[col]
            term = (("add", term, key), ("sub", term, key),
                    ("sub", key, term), ("mul", term, key))[op]
        return term, item.trace(mode, self.revision, binding)
