"""Predictive state with automatic history/context selection.

The wrapper tries a small set of generic history lag configurations, fits the
same PredictiveState for each, and chooses the configuration by held-out
multi-horizon rollout error.  No task-specific feature names or fixed history
length are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .history_context import HistoryContext, HistoryContextConfig
from .predictive_state import PredictiveState, PredictiveStateConfig


@dataclass(frozen=True)
class ContextualPredictiveStateConfig:
    history_candidates: tuple[tuple[int, ...], ...] = (
        (),
        (1,),
        (1, 2),
        (1, 2, 4),
        (1, 2, 3, 4),
    )
    predictive: PredictiveStateConfig = field(
        default_factory=PredictiveStateConfig,
    )
    val_fraction: float = 0.2
    seed: int = 0
    tolerance: float = 0.05
    abs_tolerance: float = 1e-8


class ContextualPredictiveState:
    """Select whether the state needs generic history, then compress it."""

    def __init__(self, config: ContextualPredictiveStateConfig | None = None):
        self.config = config or ContextualPredictiveStateConfig()
        self.context_: HistoryContext | None = None
        self.model_: PredictiveState | None = None
        self.current_dim_: int | None = None
        self.chosen_strides_: tuple[int, ...] | None = None
        self.candidates_: list[dict] = []
        self.val_episodes_: int = 0
        self.train_episodes_: int = 0

    def _split(self, episodes):
        unique = sorted({int(item) for item in episodes})
        rng = np.random.RandomState(self.config.seed)
        rng.shuffle(unique)
        val_count = int(round(self.config.val_fraction * len(unique)))
        val_count = min(max(val_count, 1), max(len(unique) - 1, 1))
        val = set(unique[:val_count])
        train = set(unique[val_count:])
        return sorted(train), sorted(val)

    def _features(self, context, states, actions, episodes):
        if context is None:
            return np.asarray(states, dtype=float)
        return context.transform(states, actions, episodes)

    def fit(self, states, actions, episodes):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        self.current_dim_ = int(states.shape[1])
        train_eps, val_eps = self._split(episodes)
        self.train_episodes_ = len(train_eps)
        self.val_episodes_ = len(val_eps)
        train_mask = np.isin(episodes, train_eps)
        val_mask = np.isin(episodes, val_eps)

        fitted = []
        for strides in self.config.history_candidates:
            if strides:
                context = HistoryContext(HistoryContextConfig(
                    strides=tuple(int(item) for item in strides),
                    include_current=True,
                )).fit(
                    states[train_mask], actions[train_mask], episodes[train_mask],
                )
            else:
                context = None
            train_features = self._features(
                context, states[train_mask], actions[train_mask],
                episodes[train_mask],
            )
            val_features = self._features(
                context, states[val_mask], actions[val_mask], episodes[val_mask],
            )
            model = PredictiveState(self.config.predictive).fit(
                train_features, actions[train_mask], episodes[train_mask],
            )
            score = model.score(
                val_features, actions[val_mask], episodes[val_mask],
            )
            if score is None or not np.isfinite(score):
                score = float("inf")
            self.candidates_.append({
                "strides": [int(item) for item in strides],
                "feature_dim": int(train_features.shape[1]),
                "score": float(score),
                "model": model.diagnostics(),
            })
            fitted.append((score, strides, context))
        if not fitted:
            raise ValueError("no history candidate could be fitted")
        best_score = min(item[0] for item in fitted)
        threshold = (
            best_score * (1.0 + self.config.tolerance)
            + self.config.abs_tolerance
        )
        eligible = [item for item in fitted if item[0] <= threshold]
        # Prefer the shortest history when validation scores are tied.
        eligible.sort(
            key=lambda item: (
                len(item[1]),
                item[0],
            )
        )
        _score, strides, _context = eligible[0]
        self.chosen_strides_ = tuple(int(item) for item in strides)

        if self.chosen_strides_:
            self.context_ = HistoryContext(HistoryContextConfig(
                strides=self.chosen_strides_, include_current=True,
            )).fit(states, actions, episodes)
        else:
            self.context_ = None
        features = self._features(self.context_, states, actions, episodes)
        self.model_ = PredictiveState(self.config.predictive).fit(
            features, actions, episodes,
        )
        return self

    def transform(self, states, actions, episodes):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        return self._features(self.context_, states, actions, episodes)

    def encode(self, states, actions, episodes):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        return self.model_.encode(self.transform(states, actions, episodes))

    def decode(self, latents):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        decoded = self.model_.decode(latents)
        return decoded[:, :self.current_dim_]

    def rollout(self, augmented_state, actions):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        return self.model_.rollout(augmented_state, actions)

    def diagnostics(self):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        return {
            "chosen_strides": list(self.chosen_strides_ or ()),
            "current_dim": int(self.current_dim_),
            "train_episodes": int(self.train_episodes_),
            "val_episodes": int(self.val_episodes_),
            "model": self.model_.diagnostics(),
            "candidates": list(self.candidates_),
        }
