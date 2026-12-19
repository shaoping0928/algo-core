"""Bounded relations between anonymous coordinates of the same event input.

Only fitting sees committed outcomes. A frozen map can be applied to a single
forecast or a matrix of alternative forecasts without any discovery history.
"""
from dataclasses import dataclass
from itertools import combinations, islice

import numpy as np


_OPERANDS = 32  # per source, before forming unordered pairs
_BLOCK = 32     # columns at a time when scoring potential splits


def _gains(x, y):
    """Best binary split per column, up to a common factor of len(y)."""
    order = x.argsort(axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    left = np.arange(1, len(y), dtype=float)[:, None]
    # Using counts keeps complementary partitions tied, even for rare events.
    delta = len(y) * y[order].cumsum(axis=0)[:-1] - left * y.sum()
    gain = delta**2 / (left * (len(y) - left))
    gain[sorted_x[:-1] == sorted_x[1:]] = -1.
    return gain.max(axis=0)


def _operands(columns, x, y):
    """Collapse constant, repeated and sign-reversed histories before pruning."""
    seen, unique = set(), []
    for _, i in sorted(columns):
        v = x[:, i]
        if (v == v[0]).all():
            continue
        # Reversing one operand just exchanges the sum and difference.
        if v[np.argmax(v != 0.)] < 0:
            v = -v
        key = (v + 0.).tobytes()  # normalize signed zero
        if key not in seen:
            unique.append(i)
            seen.add(key)
    if len(unique) <= _OPERANDS:
        return unique

    # Limit work on wide inputs. For small sources even two individually
    # uninformative coordinates get to compete as a pair.
    scores = []
    for start in range(0, len(unique), _BLOCK):
        block = x[:, unique[start:start + _BLOCK]]
        scores.extend(np.maximum(_gains(block, y), _gains(np.abs(block), y)))
    keep = set(np.argsort(-np.asarray(scores), kind="stable")[:_OPERANDS])
    return [i for k, i in enumerate(unique) if k in keep]


def _values(x, terms):
    left, right, signs = zip(*terms)
    with np.errstate(over="ignore"):
        result = np.abs(x[..., left] + signs * x[..., right])
    if not np.isfinite(result).all():
        raise ValueError("non-finite event relation")
    return result


@dataclass(frozen=True)
class EventRelations:
    """Original event features followed by at most max_pairs scalar relations."""
    names: tuple
    terms: tuple

    @classmethod
    def fit(cls, names, x, y, *, max_pairs=24):
        """Screen absolute sums and differences on the supplied history only."""
        names = tuple(names)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if type(max_pairs) is not int or max_pairs < 0:
            raise ValueError("nonnegative relation budget required")
        if x.ndim != 2 or x.shape[1] != len(names) or y.shape != (len(x),):
            raise ValueError("inconsistent event relation history")
        if not np.isfinite(x).all() or not ((y == 0.) | (y == 1.)).all():
            raise ValueError("expected finite event features and binary outcomes")
        if not max_pairs or len(y) < 2 or y.min() == y.max():
            return cls(names, ())

        # Read signed inputs from the event feature schema. Absolute values
        # and action codes remain available to rules as original features.
        sources = {s: [] for s in ("arrival", "before", "delta")}
        for i, name in enumerate(names):
            source, _, index = name.partition(".x")
            if source in sources and index.isdecimal():
                sources[source].append((int(index), i))

        ranked = []
        for columns in sources.values():
            operands = _operands(columns, x, y)
            terms = ((i, j, sign) for i, j in combinations(operands, 2) for sign in (-1, 1))
            while block := tuple(islice(terms, _BLOCK)):
                gains = _gains(_values(x, block), y)
                # A zero-gain relation can still help in a conjunction.
                ranked.extend((gain, term) for gain, term in zip(gains, block) if gain >= 0)

        # Different sources can yield identical histories. Store only the
        # selected signatures during fitting, and only formulas thereafter.
        chosen, extra, seen = [], [], set()
        for _, term in sorted(ranked, key=lambda row: -row[0]):
            i, j, sign = term
            key = np.abs(x[:, i] + sign * x[:, j]).tobytes()
            if key in seen:
                continue
            seen.add(key)
            chosen.append(term)
            op = "-" if sign < 0 else "+"
            extra.append(f"abs({names[i]} {op} {names[j]})")
            if len(chosen) == max_pairs:
                break
        return cls(names + tuple(extra), tuple(chosen))

    def transform(self, x):
        """Keep original column indices stable for all earlier rules."""
        x = np.asarray(x, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.names) - len(self.terms):
            raise ValueError("event relation input width changed")
        if not np.isfinite(x).all():
            raise ValueError("non-finite event input")
        if not self.terms:
            return x
        return np.concatenate((x, _values(x, self.terms)), axis=-1)
