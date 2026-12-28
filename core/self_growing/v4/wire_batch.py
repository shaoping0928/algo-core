"""Score the built-in state wirings on settled training history only.

Each row is one candidate. Column t reads the state from before feedback t.
Only the selected program is replayed on Tape to construct its live image.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def wire_predictions(
    trials: Sequence[tuple[str, float, np.ndarray]], targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pre-feedback predictions and a separate whole-trial validity mask."""
    laws, initial, drives = zip(*trials)
    u = np.stack(drives)
    state = np.empty((len(trials), len(targets) + 1), dtype=np.float64)
    state[:, 0] = initial
    np.subtract(targets, u, out=state[:, 1:])
    accum = [i for i, law in enumerate(laws) if law == "add_accum"]
    delta = [i for i, law in enumerate(laws) if law == "add_delta"]
    mul = [i for i, law in enumerate(laws) if law == "mul_track"]
    if len(accum) + len(delta) + len(mul) + laws.count("add_track") != len(trials):
        raise ValueError("unknown wire law")
    state[accum, 1:] = targets
    if mul:
        # The division guard retains the last successful write, even across
        # multiple gaps. Index zero is the initial state, not a future write.
        drive = u[mul]
        write = np.abs(drive) > 1e-3
        last = np.maximum.accumulate(write * np.arange(1, len(targets) + 1), axis=1)
        values = state[mul]
        np.divide(targets, drive, out=values[:, 1:], where=write)
        state[mul, 1:] = values[np.arange(len(mul))[:, None], last]

    invalid = ~np.all(np.abs(state) <= 1e12, axis=1)
    invalid |= ~np.all(np.abs(targets) <= 1e12)
    pred = state[:, :-1] + u
    if mul:
        pred[mul] = state[mul, :-1] * u[mul]
    if delta:
        s = state[delta]
        velocity = s[:, 1:] - s[:, :-1]
        advanced = s[:, 1:-1] + velocity[:, :-1]
        # A fault in the last feedback also invalidates the candidate.
        invalid[delta] |= ~np.all(np.abs(velocity) <= 1e12, axis=1)
        invalid[delta] |= ~np.all(np.abs(advanced) <= 1e12, axis=1)
        pred[delta, 1:] = advanced + u[delta, 1:]
    # A failed write disqualifies a trial but never changes an earlier forecast.
    valid = ~invalid & np.all(np.abs(pred) <= 1e7, axis=1)
    return pred, valid


def wire_losses(
    trials: Sequence[tuple[str, float, np.ndarray]], targets: np.ndarray, probabilistic: bool,
) -> np.ndarray:
    """Score after warm-up, but check prediction bounds on the entire trial."""
    predictions, valid = wire_predictions(trials, targets)
    if probabilistic:
        # Keep Python's ** 2 rounding for very close races on probability
        # ports. np.square can differ by one ulp from the Tape scorer.
        actual = targets[2:].tolist()
        losses = np.array([
            np.mean([(y - p) ** 2 for y, p in zip(actual, row)])
            for row in np.clip(predictions[:, 2:], 0., 1.).tolist()
        ])
    else:
        losses = np.abs(targets[2:] - predictions[:, 2:]).mean(axis=1)
    losses[~valid] = np.inf
    return losses
