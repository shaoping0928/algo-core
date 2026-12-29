"""Turn predictable variation in a rule's signed errors into a research proposal."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import numpy as np

from .branch_routing import port_losses
from .graph import HistoryFrame


@dataclass(frozen=True)
class SplitEvidence:
    parent: str
    gate: str
    threshold: float
    fit_rows: int
    check_rows: int
    check_gain_lcb: float
    strength: float
    left_offset: float
    right_offset: float


def _formal_losses(rows: Sequence[HistoryFrame], port: str, probabilistic: bool) -> np.ndarray:
    """Use the realized errors of the forecasts actually issued on these rows."""
    errors = np.array([r.residuals.get(port, np.nan) for r in rows], dtype=float)
    return np.square(errors) if probabilistic else np.abs(errors)


def propose_split(
    rows: Sequence[HistoryFrame], port: str, parents: Sequence[str], gates: Sequence[str],
    *, config, contract=None, min_side: int, compare_formal: bool = False,
) -> tuple[SplitEvidence | None, int]:
    """Fit once, check just the winner in chronological order, never use public validation.

    Only previously recorded computations are eligible. Missing historical forecasts
    cannot be backfilled with a rule that was itself trained on those observations.
    """
    if not parents or not gates:
        return None, 0
    # Keep even the earliest (70/30) editor holdout blind to this decision.
    rows = [r for r in rows if port in r.targets]
    rows = rows[:int(.70 * len(rows))]
    prob = contract.is_probability(port) if contract is not None else port in config.probability_ports
    center = np.mean if prob else np.median
    best = None
    trials = 0
    best_gain = 0.

    def column(batch, name):
        return np.asarray([r.node_values.get(name, np.nan) for r in batch], dtype=float)

    def losses(y, prediction):
        if contract is not None:
            prediction = np.array([contract.bounded(port, v) for v in prediction])
        elif config.output_bounds:
            prediction = np.array([config.bounded(port, v) for v in prediction])
        return port_losses(y, prediction, prob)

    # Every candidate is judged on the same prefix. Reserve a later block for
    # checking the single fitted split; never try the runner-up on those rows.
    check_n = max(config.min_shadow_trials, 2 * min_side)
    if len(rows) < check_n + 2 * min_side:
        return None, 0
    fit, check = rows[:-check_n], rows[-check_n:]
    for parent in parents:
        seen = [r for r in fit if parent in r.node_values]
        if len(seen) < 2 * min_side:
            continue
        y = np.array([r.targets[port] for r in seen])
        pred = column(seen, parent)
        if not np.isfinite(pred).all():
            continue
        residual = y - pred
        offset = float(center(residual))
        base = min(losses(y, pred).mean(), losses(y, pred + offset).mean())
        trials += 2
        if base <= 0. or np.ptp(residual) == 0.:
            continue
        for gate in gates:
            values = column(seen, gate)
            if not np.isfinite(values).all():
                continue
            unique = np.unique(values)
            if len(unique) < 2:
                continue
            cut = float(np.mean(unique) if len(unique) == 2 else np.median(values))
            left = values < cut
            if min(int(left.sum()), int((~left).sum())) < min_side:
                continue
            trials += 1
            a, b = float(center(residual[left])), float(center(residual[~left]))
            gain = base - losses(y, pred + np.where(left, a, b)).mean()
            if gain > best_gain:
                best_gain = gain
                best = parent, gate, cut, offset, a, b, len(seen)

    if best is None:
        return None, trials
    parent, gate, cut, offset, a, b, n = best
    pred = column(check, parent)
    values = column(check, gate)
    if not np.isfinite(pred).all() or not np.isfinite(values).all():
        return None, trials
    left = values < cut
    if min(int(left.sum()), int((~left).sum())) < 2:
        return None, trials
    y = np.array([r.targets[port] for r in check])
    split = losses(y, pred + np.where(left, a, b))
    controls = [losses(y, pred), losses(y, pred + offset)]
    trials += 3
    # Controlled ablation only. The editor needs a useful search direction
    # even when the initial offset model cannot replace the formal output.
    if compare_formal:
        formal = _formal_losses(check, port, prob)
        trials += 1
        if not np.isfinite(formal).all():
            return None, trials
        controls.append(formal)
    diffs = [v - split for v in controls]
    lower = float(min(d.mean() - config.lcb_z * d.std(ddof=1) / sqrt(len(check)) for d in diffs))
    precision = np.spacing(np.maximum(np.abs(y), np.abs(pred))).max()
    if not np.isfinite(lower) or lower <= (precision**2 if prob else precision):
        return None, trials
    strength = float(lower / min(v.mean() for v in controls))
    return SplitEvidence(parent, gate, cut, n, len(check), lower, strength, a, b), trials
