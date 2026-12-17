"""Discover a single conditional expression from already settled forecasts."""
from __future__ import annotations

from collections import Counter
import json
from math import isfinite
from numbers import Real

import numpy as np


def modulated_residuals(parent, inputs, residual, *, width=None, turn=0):
    """Fit u * (a + b * v) on ordered pairs of visible numeric operands.

    Center v with weights u² to solve the two-column least-squares fit.
    No division by individual values of u, including when a gate is zero.
    For wide inputs rotate the source and factor blocks independently:
    at most width² ordered pairs per turn, all pairs over a full cycle.
    """
    if not inputs:
        return
    keys = tuple(inputs)
    if width is None:
        width = len(keys)
    blocks = (len(keys) + width - 1) // width
    shift, source_block = divmod(turn, blocks)
    factor_block = (source_block + shift) % blocks
    sources = keys[source_block * width:(source_block + 1) * width]
    factors = keys[factor_block * width:(factor_block + 1) * width]
    target = np.asarray(residual, dtype=float)
    for source in sources:
        u = np.asarray(inputs[source], dtype=float)
        weight = u * u
        norm = weight.sum()
        if norm <= 1e-15:
            continue
        mean = u @ target / norm
        for factor in factors:
            v = np.asarray(inputs[factor], dtype=float)
            center = weight @ v / norm
            interaction = u * (v - center)
            variance = interaction @ interaction
            if variance <= 1e-15:
                continue
            slope = float(interaction @ target / variance)
            intercept = float(mean - slope * center)
            if isfinite(intercept) and isfinite(slope):
                yield ("add", parent, ("mul", source,
                                       ("add", intercept, ("mul", slope, factor))))


def _splits(key, values, minimum):
    if all(isinstance(x, bool) for x in values):
        yield key, np.asarray(values)
    elif all(isinstance(x, Real) and not isinstance(x, bool) for x in values):
        levels = sorted(set(map(float, values)))
        if not all(map(isfinite, levels)):
            return
        # Each cut is discovered on the past window only. Keep both sides
        # nonempty even when adjacent floats have no midpoint.
        for lo, hi in zip(levels, levels[1:]):
            cut = lo * .5 + hi * .5
            cut = cut if lo <= cut < hi else lo
            yield ("le", key, cut), np.asarray(values) <= cut
    elif all(isinstance(x, str) for x in values):
        for value, count in Counter(values).items():
            if minimum <= count <= len(values) - minimum:
                yield ("eq", key, "$" + json.dumps(value)), np.asarray(values) == value


def propose_selection(columns, alternatives, *, width, minimum, incumbent):
    """Pick a guard and two branches on matched positions, including abstention.

    Per-position gains are relative to the supplied forecast. A specialist
    can be useful locally even if its unconditional mean is negative.
    """
    if not alternatives:
        return None
    # Keep the existing bounded operand pool. Algebraic aliases such as
    # x + 0 and x * 1 must not crowd out a complementary operand.
    terms, seen = [], set()
    direct = sorted((k for k in columns if k in alternatives), key=lambda k: isinstance(k, str))
    extras = sorted((k for k in alternatives if k not in columns),
                    key=lambda k: -sum(max(x, 0.) for x in alternatives[k]))
    for term in direct + extras:
        signature = tuple(round(g, 12) for g in alternatives[term])
        if signature not in seen:
            terms.append(term)
            seen.add(signature)
        if len(terms) >= len(direct) + width:
            break
    gains = np.asarray([alternatives[k] for k in terms])
    gains = np.vstack((gains, np.zeros(gains.shape[1])))
    terms.append("baseline")
    totals = gains.sum(axis=1)
    best = max(incumbent, totals.max())
    proposal = None
    for key, values in columns.items():
        for predicate, mask in _splits(key, values, minimum):
            if min(mask.sum(), (~mask).sum()) < minimum:
                continue
            left = gains[:, mask].sum(axis=1)
            right = totals - left
            i, j = int(left.argmax()), int(right.argmax())
            score = left[i] + right[j]
            if i != j and score > best + 1e-15:
                proposal = ("select", predicate, terms[i], terms[j])
                best = score
    return proposal
