"""Discover a single conditional expression from already settled forecasts."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, permutations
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


def _relations(columns):
    """Predicates on two visible columns, with scalar execution semantics."""
    resolved = {k: vals for k, vals in columns.items() if all(v is not None for v in vals)}
    numeric = {k for k, vals in resolved.items()
               if all(isinstance(v, Real) and not isinstance(v, bool) for v in vals)}
    for a, b in combinations(resolved, 2):
        x, y = resolved[a], resolved[b]
        if a in numeric and b in numeric:
            yield ("le", a, b), np.asarray([u <= v for u, v in zip(x, y)])
            yield ("le", b, a), np.asarray([v <= u for u, v in zip(x, y)])
        if any(type(u) is type(v) for u, v in zip(x, y)):
            yield ("eq", a, b), np.asarray([type(u) is type(v) and u == v
                                           for u, v in zip(x, y)], dtype=bool)


def boolean_terms(columns, frontier):
    """Negate resolved Boolean features and compare visible operands directly."""
    for expr, values in frontier.items():
        if all(isinstance(v, bool) for v in values):
            yield ("not", expr)
    bits = [k for k, values in columns.items() if all(isinstance(v, bool) for v in values)]
    for a, b in permutations(bits, 2):
        yield ("or", ("not", a), b)
    for predicate, _ in _relations(columns):
        yield predicate
        yield ("not", predicate)


def propose_selection(columns, alternatives, *, width, minimum, incumbent,
                      frontier=None, measure=None, rare=None, prefer_baseline=False):
    """Pick a guard and two branches on matched positions, including abstention.

    Per-position gains are relative to the supplied forecast. A specialist
    can be useful locally even if its unconditional mean is negative.
    """
    # A pair can be useful only on one side of its own comparison. Its
    # branches may not have survived the unconditional ranking. Reuse their
    # existing frontier values, limiting each guard to its own local terms.
    local = defaultdict(list)
    if frontier is not None:
        for expr, values in frontier.items():
            if (isinstance(expr, tuple) and len(expr) == 3 and expr[1] != expr[2]
                    and expr[1] in columns and expr[2] in columns):
                if expr not in alternatives:
                    measure(expr, values)
                if expr in alternatives:
                    local[frozenset(expr[1:])].append(expr)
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
    if prefer_baseline:
        # Keep an existing decision when a constant alternative has no
        # measured advantage on this branch, even if the other branch wins.
        terms.insert(0, terms.pop())
        gains = np.roll(gains, 1, axis=0)
    totals = gains.sum(axis=1)
    best = max(incumbent, totals.max())
    unrestricted = best
    alternative = None
    proposal = None

    def offer(predicate, mask, options, scores):
        nonlocal best, proposal, unrestricted, alternative
        support = min(mask.sum(), (~mask).sum())
        if support < minimum and (rare is None or not support):
            return
        left = scores[:, mask].sum(axis=1)
        right = scores[:, ~mask].sum(axis=1)
        i, j = int(left.argmax()), int(right.argmax())
        score = left[i] + right[j]
        if rare is not None and i != j and score > unrestricted + 1e-15:
            alternative = ("select", predicate, options[i], options[j])
            unrestricted = score
        if support >= minimum and i != j and score > best + 1e-15:
            proposal = ("select", predicate, options[i], options[j])
            best = score

    for key, values in columns.items():
        for predicate, mask in _splits(key, values, minimum):
            offer(predicate, mask, terms, gains)
    for predicate, mask in _relations(columns):
        extra = [k for k in local[frozenset(predicate[1:])] if k not in terms]
        if extra:
            scores = np.vstack((gains, [alternatives[k] for k in extra]))
            offer(predicate, mask, terms + extra, scores)
        else:
            offer(predicate, mask, terms, gains)
    if rare is not None and alternative is not None and alternative != proposal:
        rare.append(alternative)
    return proposal
