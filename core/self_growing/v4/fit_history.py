"""Port-local history selection for edits, independent of live credit and recall."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .graph import HistoryFrame


def select_fit_history(history: Sequence[HistoryFrame], port: str) -> Sequence[HistoryFrame]:
    """Keep the suffix following a sustained increase in settled prediction error.

    Compare adjacent groups of settled observations of this port. A gap must
    separate 15 of 16 errors on each side, allowing a single outlier per group.
    With exchangeable continuous errors the chance per split is at most
    (1 + 16**2) / comb(32, 16). Ignore errors within roundoff of zero.
    """
    indices = [i for i, row in enumerate(history) if port in row.targets]
    # The earliest validation split among the edit kinds is 70/30. Keep
    # even the boundary search blind to the trailing validation outcomes.
    fit = indices[:int(0.70 * len(indices))]
    width = 16
    if len(fit) < 2 * width:
        return history
    errors = np.array([abs(history[i].residuals.get(port, np.nan)) for i in fit])
    errors[errors < 8 * np.finfo(float).eps] = 0.
    windows = np.lib.stride_tricks.sliding_window_view(errors, 2 * width)
    low = np.partition(windows[:, :width], -2, axis=1)[:, -2]
    high = np.partition(windows[:, width:], 1, axis=1)[:, 1]
    # Locate the rising edge itself. Adjacent offsets can pass the trimmed
    # test too, particularly when the old model predicted exactly.
    cuts = np.flatnonzero(
        np.isfinite(windows).all(axis=1) & (high > low)
        & (windows[:, width-1] <= low) & (windows[:, width] > low)
    )
    for start in reversed(cuts):
        boundary = int(start) + width
        # A more difficult region can raise residuals while the existing
        # prediction is still informative there. Require loss of predictive
        # skill against even a constant fit before excluding older evidence.
        new = fit[boundary:boundary + width]
        values = np.array([history[i].targets[port] for i in new])
        constant_mae = np.mean(np.abs(values - np.median(values)))
        if errors[boundary:boundary + width].mean() >= constant_mae:
            return history[fit[boundary]:]
    return history
