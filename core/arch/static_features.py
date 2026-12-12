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
        core_dim: int | None = None,
        core_cols: Sequence[int] | None = None,
        min_extra_corr: float = 0.0,
        min_next_corr: float = 0.0,
        max_next_cols: int = 0,
    ) -> None:
        self.drop_drift = bool(drop_drift)
        self.drop_decreasing_drift = bool(drop_decreasing_drift)
        self.augment_abs = bool(augment_abs)
        self.augment_quadratic = bool(augment_quadratic)
        self.core_dim = None if core_dim is None else int(core_dim)
        self.core_cols = None if core_cols is None else [int(c) for c in core_cols]
        self.min_extra_corr = float(min_extra_corr)
        self.min_next_corr = float(min_next_corr)
        self.max_next_cols = max(int(max_next_cols), 0)
        self.keep_cols: list[int] | None = None

    def _filter_extra_cols(
        self,
        rows: Sequence[StateTransition],
        core_cols: list[int],
        extra_cols: list[int],
    ) -> list[int]:
        if (
            self.min_extra_corr <= 0.0
            or not core_cols
            or not extra_cols
            or len(rows) < 20
        ):
            return extra_cols
        X = np.asarray([r.state.as_array() for r in rows], dtype=float)
        X_core = np.hstack([X[:, core_cols], np.ones((len(rows), 1), dtype=float)])
        gram = X_core.T @ X_core + 1e-4 * np.eye(X_core.shape[1])
        proj = X_core @ np.linalg.solve(gram, X_core.T)
        y_val = np.asarray(
            [float(r.signal.dopamine) - float(r.signal.pain) for r in rows],
            dtype=float,
        )
        y_pain = np.asarray(
            [1.0 if float(r.signal.pain) > 0.5 else 0.0 for r in rows],
            dtype=float,
        )
        r_val = y_val - proj @ y_val
        r_pain = y_pain - proj @ y_pain
        n_val = float(np.linalg.norm(r_val))
        n_pain = float(np.linalg.norm(r_pain))
        min_next_corr = float(getattr(self, "min_next_corr", 0.0))
        max_next_cols = max(int(getattr(self, "max_next_cols", 0)), 0)
        r_next = None
        n_next = None
        if min_next_corr > 0.0:
            X_next = np.asarray([r.next_state.as_array() for r in rows], dtype=float)
            d_core = X_next[:, core_cols] - X[:, core_cols]
            r_next = d_core - proj @ d_core
            n_next = np.linalg.norm(r_next, axis=0)
        kept: list[int] = []
        next_candidates: list[tuple[float, int]] = []
        for col in extra_cols:
            rc = X[:, col] - proj @ X[:, col]
            nc = float(np.linalg.norm(rc))
            if nc <= 1e-8:
                continue
            corr_val = abs(float(rc @ r_val)) / (nc * n_val) if n_val > 1e-8 else 0.0
            corr_pain = abs(float(rc @ r_pain)) / (nc * n_pain) if n_pain > 1e-8 else 0.0
            if max(corr_val, corr_pain) >= self.min_extra_corr:
                kept.append(col)
                continue
            if r_next is not None and n_next is not None:
                valid = n_next > 1e-8
                if np.any(valid):
                    dots = np.abs(rc @ r_next[:, valid])
                    corr_next = float(np.max(dots / (nc * n_next[valid])))
                    if corr_next >= min_next_corr:
                        next_candidates.append((corr_next, col))
        if next_candidates:
            if max_next_cols <= 0:
                kept.extend(col for _score, col in next_candidates)
            else:
                kept.extend(
                    self._select_orthogonal_next_cols(
                        X, proj, r_next, [c for _s, c in next_candidates],
                        min_next_corr, max_next_cols,
                    )
                )
        return kept

    @staticmethod
    def _select_orthogonal_next_cols(
        X: np.ndarray,
        proj: np.ndarray,
        r_next: np.ndarray,
        candidates: list[int],
        min_next_corr: float,
        max_next_cols: int,
    ) -> list[int]:
        """Greedy orthogonal forward selection of transition-predictive columns."""
        selected: list[int] = []
        pool = list(candidates)
        res_target = r_next.copy()
        res_cols = {col: X[:, col] - proj @ X[:, col] for col in pool}
        for _ in range(max_next_cols):
            n_t = np.linalg.norm(res_target, axis=0)
            valid = n_t > 1e-8
            if not np.any(valid) or not pool:
                break
            best_score = -1.0
            best_col = None
            for col in pool:
                rc = res_cols[col]
                nc = float(np.linalg.norm(rc))
                if nc <= 1e-8:
                    continue
                score = float(np.max(np.abs(rc @ res_target[:, valid]) / (nc * n_t[valid])))
                if score > best_score:
                    best_score = score
                    best_col = col
            if best_col is None or best_score < min_next_corr:
                break
            selected.append(best_col)
            pool.remove(best_col)
            u = res_cols[best_col]
            u = u / max(float(np.linalg.norm(u)), 1e-12)
            # Orthogonalize remaining candidates and target against chosen direction.
            res_target = res_target - np.outer(u, u @ res_target)
            for col in pool:
                res_cols[col] = res_cols[col] - float(u @ res_cols[col]) * u
        return selected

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
        else:
            keep = list(range(width))
        if self.core_cols is not None:
            core_set = set(self.core_cols)
            core_cols = [c for c in keep if c in core_set]
            extra_cols = [c for c in keep if c not in core_set]
            keep = core_cols + self._filter_extra_cols(rows, core_cols, extra_cols)
        elif self.core_dim is not None and 0 < self.core_dim < width:
            core_cols = [c for c in keep if c < self.core_dim]
            extra_cols = [c for c in keep if c >= self.core_dim]
            keep = core_cols + self._filter_extra_cols(rows, core_cols, extra_cols)
        self.keep_cols = keep if keep else list(range(width))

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
