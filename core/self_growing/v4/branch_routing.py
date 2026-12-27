"""Measure the value of a condition by how it separates competing forecasts.

Only settled fit columns belong here. The result can buy a branch trial, never
authority, credit, or a second look at validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Mapping, TypeVar

import numpy as np


Key = TypeVar("Key")


@dataclass(frozen=True)
class Partition(Generic[Key]):
    gate: Key
    threshold: float
    left: Key
    right: Key
    mae: float


def supported_assignment(left: np.ndarray, a: np.ndarray, b: np.ndarray,
                         targets: np.ndarray, min_side: int) -> bool:
    """A tie is an observed outcome, but cannot identify which route to use."""
    advantage = np.abs(targets - b) - np.abs(targets - a)
    return (np.count_nonzero(advantage[left] > 1e-8) >= min_side
            and np.count_nonzero(advantage[~left] < -1e-8) >= min_side)


def screen_partitions(
    signals: Mapping[Key, np.ndarray],
    forecasts: Mapping[Key, np.ndarray],
    targets: np.ndarray,
    min_side: int,
) -> tuple[Partition[Key] | None, int]:
    """Compare two unchanged values against the best single one on the same rows.

    Count one evaluation per forecast and one per supported partition. Bound
    pairwise work on wide ports without discarding any potential *condition*.
    Inputs are the editor's finite, aligned history matrices.
    """
    if len(targets) < 2 * min_side or len(forecasts) < 2 or not signals:
        return None, 0
    leaves = list(forecasts)
    losses = np.abs(np.asarray(list(forecasts.values()), dtype=float) - targets)
    totals = losses.sum(axis=1)
    trials = len(leaves)
    if len(leaves) > 128:
        keep = np.argsort(totals, kind="stable")[:128]
        leaves = [leaves[i] for i in keep]
        losses = losses[keep]
    # Different ports can use very different units. Two poor forecasts can
    # improve on each other while both lose to an unconditional constant.
    best_loss = min(float(totals.min()), float(np.abs(targets - np.median(targets)).sum()))
    if best_loss == 0.0:
        return None, trials

    best = None
    names = list(signals)
    for start in range(0, len(names), 128):
        batch = names[start:start + 128]
        values = np.asarray([signals[n] for n in batch], dtype=float)
        for thresholds in (np.zeros(len(batch)), np.round(np.median(values, axis=1), 5)):
            mask = values < thresholds[:, None]
            counts = mask.sum(axis=1)
            valid = np.flatnonzero((counts >= min_side) & (len(targets) - counts >= min_side))
            if not len(valid):
                continue
            trials += len(valid)
            # Sum each side directly to avoid cancellation on near-exact fits.
            left = mask[valid].astype(float) @ losses.T
            right = (~mask[valid]).astype(float) @ losses.T
            split = left.min(axis=1) + right.min(axis=1)
            i = int(split.argmin())
            if split[i] < best_loss:
                a, b = int(left[i].argmin()), int(right[i].argmin())
                if a != b:
                    best_loss = float(split[i])
                    j = valid[i]
                    best = Partition(batch[j], float(thresholds[j]), leaves[a], leaves[b],
                                     best_loss / len(targets))
    if best is not None:
        left_mask = signals[best.gate] < best.threshold
        for side, leaf in ((left_mask, best.left), (~left_mask, best.right)):
            y = targets[side]
            # Do not let an excellent fit on one side pay for an irrelevant
            # forecast on the other. Exact constant branches remain eligible.
            if np.abs(forecasts[leaf][side] - y).sum() > np.abs(y - np.median(y)).sum():
                return None, trials
    return best, trials
