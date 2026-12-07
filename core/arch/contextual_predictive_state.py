"""Predictive state with automatic history/context selection.

The wrapper tries a small set of generic history lag configurations, fits the
same PredictiveState for each, and chooses the configuration by held-out
multi-horizon rollout error.  No task-specific feature names or fixed history
length are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .event_context import EventContext, EventContextConfig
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
    try_events: bool = True
    event: EventContextConfig = field(default_factory=EventContextConfig)
    score_mode: str = "horizon"  # "mean" or "horizon"-weighted


class ContextualPredictiveState:
    """Select whether the state needs generic history, then compress it."""

    def __init__(self, config: ContextualPredictiveStateConfig | None = None):
        self.config = config or ContextualPredictiveStateConfig()
        self.context_: HistoryContext | None = None
        self.event_context_: EventContext | None = None
        self.model_: PredictiveState | None = None
        self.current_dim_: int | None = None
        self.chosen_strides_: tuple[int, ...] | None = None
        self.chosen_events_: bool = False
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

    def _build_features(
        self, states, actions, episodes, events,
        history_context, event_context,
    ):
        base = np.asarray(states, dtype=float)
        if event_context is not None:
            base = event_context.transform(
                base, actions, events, episodes,
            )
        if history_context is not None:
            base = history_context.transform(base, actions, episodes)
        return base

    def fit(self, states, actions, episodes, events=None):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        self.current_dim_ = int(states.shape[1])
        train_eps, val_eps = self._split(episodes)
        self.train_episodes_ = len(train_eps)
        self.val_episodes_ = len(val_eps)
        train_mask = np.isin(episodes, train_eps)
        val_mask = np.isin(episodes, val_eps)

        events_array = None if events is None else np.asarray(events, dtype=float)
        event_options = (
            [False, True]
            if events_array is not None and self.config.try_events
            else [False]
        )
        fitted = []
        for strides in self.config.history_candidates:
            for use_events in event_options:
                if use_events:
                    event_context = EventContext(
                        self.config.event,
                    ).fit(
                        states[train_mask], actions[train_mask],
                        events_array[train_mask], episodes[train_mask],
                    )
                    train_base = event_context.transform(
                        states[train_mask], actions[train_mask],
                        events_array[train_mask], episodes[train_mask],
                    )
                    val_base = event_context.transform(
                        states[val_mask], actions[val_mask],
                        events_array[val_mask], episodes[val_mask],
                    )
                else:
                    event_context = None
                    train_base = states[train_mask]
                    val_base = states[val_mask]
                if strides:
                    context = HistoryContext(HistoryContextConfig(
                        strides=tuple(int(item) for item in strides),
                        include_current=True,
                    )).fit(
                        train_base, actions[train_mask], episodes[train_mask],
                    )
                else:
                    context = None
                train_features = (
                    context.transform(
                        train_base, actions[train_mask], episodes[train_mask],
                    ) if context is not None else train_base
                )
                val_features = (
                    context.transform(
                        val_base, actions[val_mask], episodes[val_mask],
                    ) if context is not None else val_base
                )
                model = PredictiveState(self.config.predictive).fit(
                    train_features, actions[train_mask], episodes[train_mask],
                )
                mean_score = model.score(
                    val_features, actions[val_mask], episodes[val_mask],
                )
                if mean_score is None or not np.isfinite(mean_score):
                    score = float("inf")
                elif self.config.score_mode == "horizon":
                    per_horizon = model.diagnostics().get(
                        "per_horizon", {},
                    )
                    weighted = [
                        (int(horizon), float(value))
                        for horizon, value in per_horizon.items()
                        if np.isfinite(value)
                    ]
                    total_weight = sum(horizon for horizon, _ in weighted)
                    score = (
                        sum(horizon * value for horizon, value in weighted)
                        / total_weight
                        if total_weight else float(mean_score)
                    )
                else:
                    score = float(mean_score)
                self.candidates_.append({
                    "strides": [int(item) for item in strides],
                    "events": bool(use_events),
                    "feature_dim": int(train_features.shape[1]),
                    "score": float(score),
                    "mean_score": float(mean_score)
                    if mean_score is not None else None,
                    "model": model.diagnostics(),
                })
                fitted.append((
                    score, strides, context, event_context, bool(use_events),
                ))
        if not fitted:
            raise ValueError("no context candidate could be fitted")
        best_score = min(item[0] for item in fitted)
        threshold = (
            best_score * (1.0 + self.config.tolerance)
            + self.config.abs_tolerance
        )
        eligible = [item for item in fitted if item[0] <= threshold]
        # Prefer shorter history, then no event context, when scores are tied.
        eligible.sort(
            key=lambda item: (
                len(item[1]),
                1 if item[4] else 0,
                item[0],
            )
        )
        _score, strides, _context, _event_context, use_events = eligible[0]
        self.chosen_strides_ = tuple(int(item) for item in strides)
        self.chosen_events_ = bool(use_events)

        if self.chosen_events_:
            self.event_context_ = EventContext(self.config.event).fit(
                states, actions, events_array, episodes,
            )
            base = self.event_context_.transform(
                states, actions, events_array, episodes,
            )
        else:
            self.event_context_ = None
            base = states
        if self.chosen_strides_:
            self.context_ = HistoryContext(HistoryContextConfig(
                strides=self.chosen_strides_, include_current=True,
            )).fit(base, actions, episodes)
        else:
            self.context_ = None
        features = (
            self.context_.transform(base, actions, episodes)
            if self.context_ is not None else base
        )
        self.model_ = PredictiveState(self.config.predictive).fit(
            features, actions, episodes,
        )
        return self

    def transform(self, states, actions, episodes, events=None):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        if self.chosen_events_ and events is None:
            raise ValueError("this model requires event features")
        base = np.asarray(states, dtype=float)
        if self.event_context_ is not None:
            base = self.event_context_.transform(
                base, actions, events, episodes,
            )
        if self.context_ is not None:
            base = self.context_.transform(base, actions, episodes)
        return base

    def encode(self, states, actions, episodes, events=None):
        if self.model_ is None:
            raise RuntimeError("fit must be called first")
        return self.model_.encode(
            self.transform(states, actions, episodes, events),
        )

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
            "chosen_events": bool(self.chosen_events_),
            "score_mode": self.config.score_mode,
            "current_dim": int(self.current_dim_),
            "train_episodes": int(self.train_episodes_),
            "val_episodes": int(self.val_episodes_),
            "model": self.model_.diagnostics(),
            "candidates": list(self.candidates_),
        }
