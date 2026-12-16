"""Bounded readout of repeatable errors in a shared value regression."""
from collections import defaultdict
from heapq import nlargest

import numpy as np


def design_key(row):
    """Exact design equality, including equivalence of signed zeros."""
    x = np.asarray(row, dtype=np.float64).reshape(-1)
    return np.where(x == 0., 0., x).tobytes()


def fit_local_residuals(rows, design, targets, weights, actions, capacity):
    """Aggregate residuals of the final Bellman fit on real transitions only.

    One vote per episode, state and executed action. Missing alternatives
    abstain. Shrink by the norm of the residuals so a single outlier cannot
    create a preference. Shared offsets do not affect an action comparison.
    """
    if not capacity or not rows:
        return {}
    positions = {a: i for i, a in enumerate(actions)}
    groups = defaultdict(dict)
    seen = set()
    for i, row in enumerate(rows):
        position = row.episode, row.step
        if position in seen:
            continue
        seen.add(position)
        table = groups[design_key(design[i])]
        key = positions[row.action], row.episode
        total, n = table.get(key, (0., 0))
        table[key] = total + targets[i], n + 1

    def candidates():
        matrix = np.asarray(weights)
        for key, table in groups.items():
            if len(table) < 2 * len(actions):
                continue
            estimates = matrix @ np.frombuffer(key, dtype=np.float64)
            count, total, squares = np.zeros((3, len(actions)))
            for (index, _), (value, n) in table.items():
                error = value / n - estimates[index]
                count[index] += 1
                total[index] += error
                squares[index] += error * error
            if count.min() < 2:
                continue
            shift = np.sign(total) * np.maximum(0., np.abs(total) - np.sqrt(squares)) / (count + 1)
            spread = float(np.ptp(shift))
            if spread > 0. and np.isfinite(spread):
                yield spread, key, shift - shift.mean()

    return {k: v for _, k, v in nlargest(capacity, candidates(), key=lambda item: item[0])}
