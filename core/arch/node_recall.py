"""Causal memory operands for a single observed-coordinate prediction.

Discovery can read settled facts. Reconstruct each operand as of the issue
address, never from the current end of the tree or the answer at that address.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from random import Random

import numpy as np

from .concepts import ConceptGraph


@dataclass(frozen=True)
class Operand:
    kind: str
    coord: int

    @property
    def historical(self):
        return self.kind not in ("now", "action")

    def __str__(self):
        return "action" if self.kind == "action" else f"{self.kind}(x{self.coord})"


class Prefix:
    """A read-only cursor, including a cache private to this internal clock."""

    def __init__(self, tree, stop, episode, current, action, lookback, *, frames=None):
        self.tree, self.stop, self.episode = tree, stop, episode
        self.current, self.action = current, action
        self.floor = max(0, stop - lookback)
        self.frames = {} if frames is None else frames

    def read(self, key):
        """Return value and source address. A missing observation is not zero."""
        i = key.coord
        if key.kind == "now":
            return self.current[i], None
        if key.kind == "action":
            return float(self.action), None
        if key.kind == "stage":
            stages = self.tree.passages
            pos = bisect_right(stages, self.stop, key=lambda p: p.stop) - 1
            if pos >= 0:
                p = stages[pos]
                if p.episode == self.episode and p.end == "cut":
                    return p.mean[i], (p.first, p.stop)
            return None, None
        if key.kind not in ("lag", "change", "residual"):
            raise ValueError("unknown memory read")
        for index in range(self.stop - 1, self.floor - 1, -1):
            if index not in self.frames:
                self.frames[index] = self.tree.frames[index]
            f = self.frames[index]
            if f.episode != self.episode or f.done:
                break
            if key.kind == "residual":
                if f.prediction is None:
                    return None, None
                return f.after[i] - f.prediction[i], (index, index + 1)
            if key.kind == "lag" or f.before[i] != self.current[i]:
                return f.before[i], (index, index + 1)
        return None, None


@dataclass(frozen=True)
class Expression:
    op: str
    args: tuple[Operand, ...]
    scale: float | None = None

    def __str__(self):
        body = f"{self.op}({','.join(map(str, self.args))})"
        return body if self.scale is None else f"baseline+({self.scale!r})*{body}"

    @property
    def reads(self):
        return tuple(dict.fromkeys(k for k in self.args if k.historical))

    def evaluate(self, prefix, cache, baseline):
        values = {k: cache[k] if k.historical else prefix.read(k)[0] for k in self.args}
        if None in values.values():
            return None
        with np.errstate(all="ignore"):
            value = (values[self.args[0]] if self.op == "copy" else
                     ConceptGraph.apply_numeric((self.op, *self.args), values))
            if self.scale is not None:
                value = baseline + self.scale * value
        return float(value) if isfinite(value) else None


@dataclass(frozen=True)
class Proposal:
    expression: Expression
    local: Expression | None
    gain: float
    examples: tuple[int, ...]


def propose(tree, addresses, frames, coord, config, turn):
    """Search for an increment over both the issued and best memory-free read.

    Scan *all* recent forecast opportunities including correct predictions.
    A promising joint term may have two individually uninformative operands.
    Missing reads abstain on their actual opportunity, including during fitting.
    """
    cache = dict(zip(addresses, frames, strict=True))
    rows = [Prefix(tree, i, f.episode, f.before, f.action, config.lookback, frames=cache)
            for i, f in zip(addresses, frames)]
    expected = np.array([f.prediction[coord] for f in frames])
    target = np.array([f.after[coord] for f in frames])
    n = len(frames[0].before)
    # Rotate the search frontier for wide observations. Neither a tiny
    # univariate effect nor an absent co-change edge excludes a coordinate.
    # Reshuffle after each sweep so pairs in different blocks can meet.
    indices = list(range(n))
    if n > config.width:
        sweep, block = divmod(turn, (n + config.width - 1) // config.width)
        Random(config.seed + sweep).shuffle(indices)
        start = min(block * config.width, n - config.width)
        indices = indices[start:start + config.width]
    keys = [Operand(kind, i) for kind in ("now", "stage", "change", "lag", "residual")
            for i in indices]
    keys.append(Operand("action", 0))
    columns = {}
    for key in keys:
        values = np.asarray([r.read(key)[0] for r in rows], dtype=float)
        if np.isfinite(values).any():
            columns[key] = values

    with np.errstate(all="ignore"):
        base = (expected - target)**2
        terms, candidates, historical = [], [], []
        for term, values in ConceptGraph().numeric_expressions(columns):
            expr = (Expression("copy", term) if len(term) == 1 else
                    Expression(term[0], term[1:]))
            if len(expr.reads) + 1 > config.budget:
                continue
            terms.append(expr)
            historical.append(bool(expr.reads))
            candidates.append(values)
        # A good continuous baseline may only need a small correction.
        # Fit one coefficient on past residuals. Charge the same comparison
        # to current-only expressions, and freeze the coefficient for trial.
        values = np.stack(candidates)
        available = np.isfinite(values)
        direct = np.where(available, (target - values)**2, base)
        signed = target - expected
        z = np.where(available, values, 0.)
        scales = (z * signed).sum(axis=1) / (z * z).sum(axis=1)
        corrected = (signed - scales[:, None] * z)**2
        losses = np.stack((direct, corrected))
        scores = losses.mean(axis=2)
        scores[~np.isfinite(scores)] = np.inf

    def best(memory):
        masked = np.where(np.asarray(historical) == memory, scores, np.inf)
        mode, j = np.unravel_index(masked.argmin(), masked.shape)
        if masked[mode, j] >= base.mean():
            return base.mean(), None, base
        expr = terms[j]
        if mode:
            expr = Expression(expr.op, expr.args, float(scales[j]))
        return scores[mode, j], expr, losses[mode, j]

    score, expr, loss = best(True)
    local_score, local, reference = best(False)
    if expr is None or not isfinite(local_score) or score >= local_score:
        return None
    # Addresses explain the proposal, never count as validation evidence.
    examples = tuple(dict.fromkeys(addresses[int(i)] for i in
                                   (signed.argmin(), signed.argmax(), (reference - loss).argmax())))
    return Proposal(expr, local, float(local_score - score), examples)
