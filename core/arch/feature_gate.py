"""Feature utility gate with fast/slow forgetting.

A feature is not admitted just because it fires often.  It must have support,
cross-context coverage, and measurable association with the next state, state
change, or outcome.  Each feature keeps fast and slow utility estimates; a
feature that stops being predictive decays, while a stable feature survives.
The gate multiplies the design matrix, so the model dimension stays fixed.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .types import State, StateTransition


class FeatureGate:
    """Gate a fixed-width state feature map by decayed predictive utility."""

    def __init__(
        self,
        feature_map,
        protected_from: Optional[int] = None,
        fast_decay: float = 0.5,
        slow_decay: float = 0.9,
        threshold: float = 0.5,
        temperature: float = 0.1,
        min_std: float = 1e-8,
        validation_fraction: float = 0.3,
    ):
        self.feature_map = feature_map
        self.protected_from = (
            None if protected_from is None else int(protected_from)
        )
        self.fast_decay = float(np.clip(fast_decay, 0.0, 1.0))
        self.slow_decay = float(np.clip(slow_decay, 0.0, 1.0))
        self.threshold = float(threshold)
        self.temperature = max(float(temperature), 1e-6)
        self.min_std = float(min_std)
        self.validation_fraction = float(
            np.clip(validation_fraction, 0.0, 0.9)
        )
        self.fast = None
        self.slow = None
        self.gate = None

    @property
    def dim(self) -> int:
        return int(self.feature_map.dim)

    def _ensure(self, size: int) -> None:
        if self.gate is not None and self.gate.size == size:
            return
        self.fast = np.zeros(size, dtype=float)
        self.slow = np.zeros(size, dtype=float)
        self.gate = np.ones(size, dtype=float)

    @staticmethod
    def _corr_gain(feature: np.ndarray, target: np.ndarray) -> float:
        if feature.size < 2:
            return 0.0
        feature = feature - feature.mean()
        target = target - target.mean()
        denominator = float(
            np.linalg.norm(feature) * np.linalg.norm(target)
        )
        if denominator <= 1e-12:
            return 0.0
        correlation = float(np.dot(feature, target) / denominator)
        return float(np.clip(correlation * correlation, 0.0, 1.0))

    def _batch_scores(
        self, design: np.ndarray, rows: Sequence[StateTransition],
    ) -> np.ndarray:
        n_features = design.shape[1]
        scores = np.zeros(n_features, dtype=float)
        if len(rows) < 2:
            return scores
        states = np.asarray(
            [row.state.as_array() for row in rows], dtype=float,
        )
        next_states = np.asarray(
            [row.next_state.as_array() for row in rows], dtype=float,
        )
        deltas = next_states - states
        outcomes = np.asarray(
            [
                [float(row.signal.pain), float(row.signal.dopamine),
                 float(bool(row.signal.done))]
                for row in rows
            ],
            dtype=float,
        )
        contexts = np.asarray([int(row.episode) for row in rows], dtype=int)
        unique_contexts = np.unique(contexts)
        for index in range(n_features):
            feature = design[:, index]
            std = float(np.std(feature))
            if std <= self.min_std:
                continue
            support = float(np.mean(np.abs(feature) > self.min_std))
            context_count = 0
            for context in unique_contexts:
                local = feature[contexts == context]
                if len(local) > 1 and float(np.std(local)) > self.min_std:
                    context_count += 1
            coverage = (
                float(context_count) / float(len(unique_contexts))
                if len(unique_contexts) else 0.0
            )
            prediction_gain = max(
                self._corr_gain(feature, next_states[:, dim])
                for dim in range(next_states.shape[1])
            )
            delta_gain = max(
                self._corr_gain(feature, deltas[:, dim])
                for dim in range(deltas.shape[1])
            )
            outcome_gain = max(
                self._corr_gain(feature, outcomes[:, dim])
                for dim in range(outcomes.shape[1])
            )
            scores[index] = (
                0.05 * support
                + 0.05 * coverage
                + 0.35 * prediction_gain
                + 0.35 * delta_gain
                + 0.10 * outcome_gain
            )
        return scores

    def _validation_rows(
        self, transitions: Sequence[StateTransition],
    ) -> Sequence[StateTransition]:
        rows = list(transitions)
        if self.validation_fraction <= 0.0 or len(rows) < 4:
            return rows
        episodes = sorted({int(row.episode) for row in rows})
        if len(episodes) < 2:
            return rows
        count = max(
            1,
            int(round(len(episodes) * self.validation_fraction)),
        )
        chosen = set(episodes[-count:])
        validation = [row for row in rows if int(row.episode) in chosen]
        return validation if len(validation) >= 2 else rows

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        self.feature_map.fit(transitions)
        rows = self._validation_rows(transitions)
        design = np.stack([
            self.feature_map.transform(row.state) for row in rows
        ]) if rows else None
        size = self.dim
        self._ensure(size)
        if design is None or len(design) < 2:
            return
        scores = self._batch_scores(design, list(rows))
        target = 1.0 / (
            1.0 + np.exp(-(scores - self.threshold) / self.temperature)
        )
        self.fast = (
            self.fast_decay * self.fast
            + (1.0 - self.fast_decay) * target
        )
        self.slow = (
            self.slow_decay * self.slow
            + (1.0 - self.slow_decay) * target
        )
        self.gate = 0.5 * (self.fast + self.slow)
        if self.protected_from is not None:
            self.gate[self.protected_from:] = 1.0
        self.gate = np.clip(self.gate, 0.0, 1.0)

    def transform(self, state: State) -> np.ndarray:
        vector = np.asarray(
            self.feature_map.transform(state), dtype=float,
        )
        self._ensure(vector.size)
        return vector * self.gate

    def summary(self) -> dict:
        if self.gate is None:
            return dict(active=0, mean_gate=0.0, gate=[])
        return dict(
            active=int(np.sum(self.gate >= 0.5)),
            mean_gate=float(np.mean(self.gate)),
            gate=[float(value) for value in self.gate],
        )
