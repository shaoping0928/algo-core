"""Static state feature extraction for the prediction/search path.

This module owns the deterministic part of the state -> design-matrix mapping:

  - dropping pure-clock / monotone drift channels;
  - optional absolute-value augmentation;
  - optional quadratic expansion.

It deliberately contains no targets, no rules and no world dynamics.  The
regression field receives the resulting design matrix; later phases can move
ownership of this object from the field to ``ReadoutBank`` / the planner.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .types import StateTransition


def _is_pure_clock(
    by_episode: dict[int, list[StateTransition]], col: int,
) -> bool:
    """True when a channel is a deterministic function of time.

    A pure clock has the same value at step ``t`` in every episode.  This
    distinguishes the alive counter (or a countdown) from informative
    decreasing features such as a pipe-distance channel, which varies by
    episode even though it is monotone within one episode.
    """
    by_step: dict[int, list[float]] = {}
    for items in by_episode.values():
        for row in items:
            by_step.setdefault(int(row.step), []).append(
                float(row.state.as_array()[col])
            )
    shared = [values for values in by_step.values() if len(values) >= 2]
    if len(shared) < 2:
        return False
    return all(float(np.std(values)) <= 1e-6 for values in shared)


def _detect_monotone_drift(
    rows: Sequence[StateTransition], width: int,
    drop_decreasing: bool = False,
) -> set[int]:
    """Identify channels that advance at a near-constant positive rate."""
    by_episode: dict[int, list[StateTransition]] = {}
    for row in rows:
        by_episode.setdefault(int(row.episode), []).append(row)
    drift: set[int] = set()
    for col in range(width):
        usable = 0
        mono_const = 0
        for items in by_episode.values():
            if len(items) < 4:
                continue
            items_sorted = sorted(items, key=lambda r: int(r.step))
            series = np.asarray(
                [float(r.state.as_array()[col]) for r in items_sorted],
                dtype=float,
            )
            if abs(float(series[-1] - series[0])) < 1e-8:
                continue
            usable += 1
            diff = np.diff(series)
            mean_diff = float(np.mean(diff))
            if drop_decreasing:
                mean_diff = abs(mean_diff)
            if (
                float(np.std(diff)) < 1e-5
                and mean_diff > 0.0
                and _is_pure_clock(by_episode, col)
            ):
                mono_const += 1
        if (
            usable > 0
            and mono_const / usable >= 0.9
            and _is_pure_clock(by_episode, col)
        ):
            drift.add(col)
    return drift


class StaticStateFeatures:
    """Deterministic state-column selection and augmentation.

    ``fit`` only inspects transition columns for drift/clock channels.  It does
    not fit targets, forests or rules.
    """

    def __init__(
        self,
        drop_drift: bool = True,
        drop_decreasing_drift: bool = False,
        augment_abs: bool = True,
        augment_quadratic: bool = False,
    ) -> None:
        self.drop_drift = bool(drop_drift)
        self.drop_decreasing_drift = bool(drop_decreasing_drift)
        self.augment_abs = bool(augment_abs)
        self.augment_quadratic = bool(augment_quadratic)
        self.keep_cols: list[int] | None = None

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        rows = list(transitions)
        if not rows:
            self.keep_cols = None
            return
        width = int(rows[0].next_state.dim)
        if self.drop_drift:
            drift = _detect_monotone_drift(
                rows, width, self.drop_decreasing_drift,
            )
            keep = [col for col in range(width) if col not in drift]
            self.keep_cols = keep if keep else list(range(width))
        else:
            self.keep_cols = list(range(width))

    def select(
        self, states: np.ndarray, keep_cols=None,
    ) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        cols = self.keep_cols if keep_cols is None else keep_cols
        return states[:, cols] if cols is not None else states

    @staticmethod
    def interaction_design(
        states: np.ndarray, *, quadratic: bool = True,
    ) -> np.ndarray:
        """Build linear or quadratic-interaction design matrix from features."""
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        if not quadratic or states.shape[1] == 0:
            return states
        parts = [states]
        for index in range(states.shape[1]):
            parts.append((states[:, index] ** 2)[:, None])
        for first in range(states.shape[1]):
            for second in range(first + 1, states.shape[1]):
                parts.append((states[:, first] * states[:, second])[:, None])
        return np.concatenate(parts, axis=1)

    def expand(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        parts = [states]
        if self.augment_abs:
            parts.append(np.abs(states))
        if self.augment_quadratic:
            quad = self.interaction_design(states, quadratic=True)
            if quad.shape[1] > states.shape[1]:
                parts.append(quad[:, states.shape[1]:])
        return np.concatenate(parts, axis=1)

    def transform(
        self, states: np.ndarray, keep_cols=None,
    ) -> np.ndarray:
        return self.expand(self.select(states, keep_cols))
