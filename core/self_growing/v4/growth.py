"""Match forward computations to missing operands of a partial expression.

Only fit rows enter this search. A match buys a forward trial, never a label
for the operand, a verified gain or the right to supply a prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..operators import ExprNode


@dataclass
class Match:
    error: float
    leaf: ExprNode
    path: tuple[tuple[str, ExprNode], ...]

    def steps(self):
        """Expose the intermediate computations before their consumers."""
        value = self.leaf
        yield value
        for op, partner in reversed(self.path):
            value = ExprNode("call", op, (value, partner))
            yield value


def meet(
    values: Mapping[tuple, tuple[ExprNode, np.ndarray]],
    target: np.ndarray,
    budget: int,
    rounds: int,
) -> tuple[list[Match], int, int]:
    """Rank bounded contexts y ≈ offset + gain * hole by their best available fill.

    Working in output space avoids dividing by small operands. The squared
    distance identity permits matching all contexts to the same feature bank
    with matrix products, without constructing a tree for every pair.
    """
    if budget < 6 or not values:
        return [], 0, 0
    exprs, arrays = zip(*values.values())
    base = [i for i, e in enumerate(exprs) if e.kind == "var"]
    if not base:
        return [], 0, 0
    # Fixed-size fit sketch. Full evaluation, calibration and holdout belong
    # to the normal editor. Failed searches are billed too.
    rows = np.linspace(0, len(target)-1, min(len(target), 32), dtype=int)
    x, y = np.stack(arrays)[:, rows], target[rows]
    leaves = np.concatenate((x, np.abs(x), x*x))
    leaves2 = leaves * leaves
    norm = np.linalg.norm(x, axis=1)
    paired = [i for i, e in enumerate(exprs) if e.kind == "call" and len(e.args) == 2]
    width = min(4, max(1, budget // 15))
    states = [(np.ones_like(y), np.zeros_like(y), ())]
    matches = []
    spent = 0
    for _ in range(min(rounds+1, 4)):
        offsets, gains, paths = [], [], []
        for gain, offset, path in states:
            # In addition to the original inputs, a previously composed
            # feature can be a useful operand on the outside of the hole.
            corr = np.abs(x @ ((y-offset)*gain)) / np.maximum(norm, 1e-10)
            donors = base + sorted(paired, key=lambda i: -corr[i])[:2]
            for i in donors:
                delta = gain * x[i]
                for op, m, b in (("add", gain, offset+delta), ("sub", gain, offset-delta),
                                 ("mul", delta, offset)):
                    gains.append(m)
                    offsets.append(b)
                    paths.append(path + ((op, exprs[i]),))
        if not paths:
            break
        m, r = np.stack(gains), y - np.stack(offsets)
        spent += len(paths)
        scores = (np.sum(r*r, axis=1)[:, None] + (m*m) @ leaves2.T
                  - 2.0 * (m*r) @ leaves.T)
        best = np.argmin(scores, axis=1)
        errors = np.maximum(0., scores[np.arange(len(paths)), best])
        states = []
        seen = set()
        for j in np.argsort(errors, kind="stable"):
            key = (gains[j].tobytes(), offsets[j].tobytes())
            if key in seen:
                continue
            seen.add(key)
            transform, idx = divmod(int(best[j]), len(exprs))
            leaf = exprs[idx]
            if transform:
                leaf = ExprNode("call", ("abs", "sq")[transform-1], (leaf,))
            matches.append(Match(float(errors[j]), leaf, paths[j]))
            states.append((gains[j], offsets[j], paths[j]))
            if len(states) == width:
                break
        if min(errors) < 1e-12:
            break
    matches.sort(key=lambda match: match.error)
    return matches, spent, len(leaves)
