"""Task-agnostic multi-horizon predictive state compression.

The component receives a stream of low-level state vectors, actions and episode
ids.  It learns a low-dimensional linear condensation ``z = P x`` together with
a latent transition model.  The projection and its dimension are selected only
by held-out multi-horizon rollout error; there are no task names, task-specific
features, or fixed dimensions.

This is an experimental component.  It is not wired into the default stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PredictiveStateConfig:
    horizons: tuple[int, ...] = (1, 5, 10, 20)
    max_dim: int | None = None
    ridge: float = 1e-2
    tolerance: float = 0.05
    abs_tolerance: float = 1e-4
    modes: tuple[str, ...] = ("pca", "predictive")
    val_fraction: float = 0.2
    seed: int = 0


@dataclass
class _Candidate:
    mode: str
    dim: int
    projection: np.ndarray
    dynamics: tuple[np.ndarray, np.ndarray, np.ndarray]
    decoder: tuple[np.ndarray, np.ndarray, np.ndarray]
    score: float = float("inf")
    per_horizon: dict[int, float] = field(default_factory=dict)


def _ridge_fit(X: np.ndarray, Y: np.ndarray, ridge: float):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + ridge * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _ridge_predict(model, X: np.ndarray) -> np.ndarray:
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _as_action_matrix(actions: np.ndarray, values=None):
    """Encode 1D discrete actions, or keep 1D continuous actions as one column."""
    actions = np.asarray(actions)
    if actions.ndim == 2:
        return actions.astype(float), "continuous", None
    flat = actions.reshape(-1)
    if values is not None:
        mapping = {float(value): index for index, value in enumerate(values)}
        matrix = np.zeros((len(flat), len(values)), dtype=float)
        for row, value in enumerate(flat):
            column = mapping.get(float(value))
            if column is not None:
                matrix[row, column] = 1.0
        return matrix, "onehot", np.asarray(values, dtype=float)
    unique = np.unique(flat)
    integer_like = np.all(np.abs(flat - np.round(flat)) < 1e-9)
    if integer_like and 1 < len(unique) <= 32 and len(unique) < max(4, len(flat) // 2):
        mapping = {float(value): index for index, value in enumerate(unique)}
        matrix = np.zeros((len(flat), len(unique)), dtype=float)
        for row, value in enumerate(flat):
            matrix[row, mapping[float(value)]] = 1.0
        return matrix, "onehot", unique
    return flat.astype(float)[:, None], "continuous", None


class PredictiveState:
    """Learn a multi-horizon sufficient low-dimensional state."""

    def __init__(self, config: PredictiveStateConfig | None = None):
        self.config = config or PredictiveStateConfig()
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.action_mean_: np.ndarray | None = None
        self.action_scale_: np.ndarray | None = None
        self.action_kind_: str = "continuous"
        self.action_values_: np.ndarray | None = None
        self.chosen_: _Candidate | None = None
        self.candidates_: list[dict] = []
        self._episodes: dict[int, np.ndarray] = {}
        self._horizon_var: dict[int, np.ndarray] = {}
        self._train_episodes: list[int] = []
        self._val_episodes: list[int] = []

    # ------------------------------------------------------------------
    # data preparation
    # ------------------------------------------------------------------
    def _prepare(self, states, actions, mask=None):
        states = np.asarray(states, dtype=float)
        action_matrix, action_kind, action_values = _as_action_matrix(actions)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        if len(states) != len(action_matrix):
            raise ValueError("states and actions must have the same length")
        self.action_kind_ = action_kind
        self.action_values_ = action_values
        reference = states if mask is None else states[np.asarray(mask, dtype=bool)]
        reference_actions = (
            action_matrix if mask is None
            else action_matrix[np.asarray(mask, dtype=bool)]
        )
        if len(reference) == 0:
            raise ValueError("predictive-state fit has no training rows")
        self.mean_ = reference.mean(axis=0, keepdims=True)
        self.scale_ = reference.std(axis=0, keepdims=True) + 1e-8
        self.action_mean_ = reference_actions.mean(axis=0, keepdims=True)
        self.action_scale_ = reference_actions.std(axis=0, keepdims=True) + 1e-8
        return states, action_matrix

    def _standardize_states(self, states):
        return (np.asarray(states, dtype=float) - self.mean_) / self.scale_

    def _standardize_actions(self, actions):
        return (np.asarray(actions, dtype=float) - self.action_mean_) / self.action_scale_

    def _group_episodes(self, episodes):
        grouped: dict[int, list[int]] = {}
        for index, episode in enumerate(episodes):
            grouped.setdefault(int(episode), []).append(index)
        return {
            key: np.asarray(sorted(value), dtype=int)
            for key, value in grouped.items()
        }

    def _split_episodes(self, episodes):
        unique = sorted({int(item) for item in episodes})
        rng = np.random.RandomState(self.config.seed)
        rng.shuffle(unique)
        val_count = int(round(self.config.val_fraction * len(unique)))
        val_count = min(max(val_count, 1), max(len(unique) - 1, 1))
        val = set(unique[:val_count])
        train = set(unique[val_count:])
        return sorted(train), sorted(val)

    # ------------------------------------------------------------------
    # projections
    # ------------------------------------------------------------------
    def _pca_projection(self, xs: np.ndarray, dim: int):
        _u, _s, vt = np.linalg.svd(xs, full_matrices=False)
        basis = vt[:dim]
        if dim > basis.shape[0]:
            pad = np.eye(xs.shape[1])[basis.shape[0]:dim]
            basis = np.vstack([basis, pad])
        return basis.T

    def _predictive_projection(self, xs, future, dim):
        # Reduced-rank regression: state directions with the largest mapping
        # to the standardized multi-horizon future stack.
        y_scale = future.std(axis=0, keepdims=True) + 1e-8
        ys = future / y_scale
        model = _ridge_fit(xs, ys, self.config.ridge)
        weights = model[2]
        u, _s, _vt = np.linalg.svd(weights, full_matrices=True)
        return u[:, :dim]

    def _future_stack(self, xs, grouped, episodes, max_horizon):
        current = []
        future = []
        for episode in episodes:
            indices = grouped[episode]
            for position in range(len(indices) - max_horizon):
                current.append(xs[indices[position]])
                future.append(np.concatenate([
                    xs[indices[position + horizon]]
                    for horizon in self.config.horizons
                ]))
        if not future:
            return (
                np.zeros((0, xs.shape[1])),
                np.zeros((0, xs.shape[1] * len(self.config.horizons))),
            )
        return np.vstack(current), np.vstack(future)

    # ------------------------------------------------------------------
    # candidate fitting
    # ------------------------------------------------------------------
    def _fit_candidate(self, xs, actions, grouped, episodes, mode, dim):
        # Build consecutive-transition pairs inside the selected episodes.
        dyn_x, dyn_y = [], []
        for episode in episodes:
            indices = grouped[episode]
            for left, right in zip(indices[:-1], indices[1:]):
                dyn_x.append((left, right))
        if not dyn_x:
            return None
        # Projection is fitted on current states only.
        if mode == "pca":
            projection = self._pca_projection(
                xs[[left for left, _right in dyn_x]], dim,
            )
        elif mode == "predictive":
            max_horizon = max(self.config.horizons)
            current, future = self._future_stack(
                xs, grouped, episodes, max_horizon,
            )
            if len(future) < 8:
                return None
            projection = self._predictive_projection(current, future, dim)
        else:
            raise ValueError("unknown projection mode: %s" % mode)

        latent = xs @ projection
        X_dyn = np.column_stack([
            np.vstack([latent[left] for left, _right in dyn_x]),
            np.vstack([self._standardize_actions(actions[left])[0]
                       for left, _right in dyn_x]),
            np.ones((len(dyn_x), 1)),
        ])
        Y_dyn = np.vstack([latent[right] for _left, right in dyn_x])
        dynamics = _ridge_fit(X_dyn, Y_dyn, self.config.ridge)

        decoder_indices = np.concatenate([
            grouped[episode] for episode in episodes
        ]) if episodes else np.zeros(0, dtype=int)
        if len(decoder_indices) == 0:
            return None
        X_dec = np.column_stack([
            latent[decoder_indices],
            np.ones((len(decoder_indices), 1)),
        ])
        decoder = _ridge_fit(
            X_dec, xs[decoder_indices], self.config.ridge,
        )
        return _Candidate(
            mode=mode,
            dim=int(dim),
            projection=projection,
            dynamics=dynamics,
            decoder=decoder,
        )

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def _horizon_variances(self, xs, grouped, episodes):
        variances = {}
        for horizon in self.config.horizons:
            rows = []
            for episode in episodes:
                indices = grouped[episode]
                for position in range(len(indices) - horizon):
                    rows.append(xs[indices[position + horizon]])
            variances[horizon] = (
                np.var(np.vstack(rows), axis=0) + 1e-8
                if rows else np.ones(xs.shape[1])
            )
        return variances

    def _evaluate_candidate(self, candidate, xs, actions, grouped, episodes):
        scores = {}
        for horizon in self.config.horizons:
            errors = []
            for episode in episodes:
                indices = grouped[episode]
                for pos, left in enumerate(indices):
                    if pos + horizon >= len(indices):
                        continue
                    latent = xs[left] @ candidate.projection
                    for offset in range(horizon):
                        action = self._standardize_actions(
                            actions[indices[pos + offset]]
                        )[0]
                        latent = _ridge_predict(candidate.dynamics, np.concatenate([
                            latent, action, [1.0],
                        ])[None, :])[0]
                    decoded = _ridge_predict(
                        candidate.decoder,
                        np.concatenate([latent, [1.0]])[None, :],
                    )[0]
                    actual = xs[indices[pos + horizon]]
                    errors.append((decoded - actual) ** 2)
            if not errors:
                continue
            variance = self._horizon_var[horizon]
            per_view = np.mean(np.vstack(errors), axis=0) / variance
            scores[horizon] = float(np.mean(per_view))
        if not scores:
            return None
        candidate.per_horizon = scores
        candidate.score = float(np.mean(list(scores.values())))
        return candidate.score

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fit(self, states, actions, episodes):
        grouped = self._group_episodes(episodes)
        train_eps, val_eps = self._split_episodes(episodes)
        train_mask = np.isin(np.asarray(episodes), train_eps)
        states, action_matrix = self._prepare(states, actions, train_mask)
        xs = self._standardize_states(states)
        self._episodes = grouped
        self._train_episodes = train_eps
        self._val_episodes = val_eps
        self._horizon_var = self._horizon_variances(xs, grouped, train_eps)

        max_dim = min(
            int(self.config.max_dim or xs.shape[1]),
            xs.shape[1],
        )
        candidates: list[_Candidate] = []
        for mode in self.config.modes:
            for dim in range(1, max_dim + 1):
                candidate = self._fit_candidate(
                    xs, action_matrix, grouped, train_eps, mode, dim,
                )
                if candidate is None:
                    continue
                score = self._evaluate_candidate(
                    candidate, xs, action_matrix, grouped, val_eps,
                )
                if score is not None:
                    candidates.append(candidate)
        if not candidates:
            raise ValueError("no predictive-state candidate could be fitted")
        candidates.sort(key=lambda item: item.score)
        best = candidates[0]
        threshold = (
            best.score * (1.0 + self.config.tolerance)
            + self.config.abs_tolerance
        )
        eligible = [item for item in candidates if item.score <= threshold]
        # Prefer the smallest dimension; break ties by score and mode order.
        eligible.sort(
            key=lambda item: (
                item.dim,
                item.score,
                self.config.modes.index(item.mode),
            )
        )
        chosen = eligible[0]

        # Refit the selected mode/dimension on train + validation episodes.
        final_eps = sorted(set(train_eps) | set(val_eps))
        final = self._fit_candidate(
            xs, action_matrix, grouped, final_eps, chosen.mode, chosen.dim,
        )
        if final is None:
            final = chosen
        final.score = chosen.score
        final.per_horizon = dict(chosen.per_horizon)
        self.chosen_ = final
        self.candidates_ = [
            {
                "mode": item.mode,
                "dim": int(item.dim),
                "score": float(item.score),
                "per_horizon": {
                    str(key): float(value)
                    for key, value in item.per_horizon.items()
                },
            }
            for item in candidates
        ]
        return self

    def score(self, states, actions, episodes):
        """Held-out score for the current model on a separate episode set."""
        if self.chosen_ is None:
            raise RuntimeError("fit must be called first")
        states = np.asarray(states, dtype=float)
        xs = self._standardize_states(states)
        if self.action_kind_ == "onehot":
            action_matrix, _kind, _values = _as_action_matrix(
                actions, self.action_values_,
            )
        else:
            action_matrix = np.asarray(actions, dtype=float)
            if action_matrix.ndim == 1:
                action_matrix = action_matrix[:, None]
        grouped = self._group_episodes(episodes)
        return self._evaluate_candidate(
            self.chosen_, xs, action_matrix, grouped,
            sorted({int(item) for item in episodes}),
        )

    def encode(self, states):
        if self.chosen_ is None:
            raise RuntimeError("fit must be called first")
        xs = self._standardize_states(states)
        return xs @ self.chosen_.projection

    def decode(self, latents):
        if self.chosen_ is None:
            raise RuntimeError("fit must be called first")
        latents = np.asarray(latents, dtype=float)
        decoded = _ridge_predict(
            self.chosen_.decoder,
            np.column_stack([latents, np.ones((len(latents), 1))]),
        )
        return decoded * self.scale_ + self.mean_

    def rollout(self, state, actions):
        """Roll out from one state with a sequence of raw actions."""
        if self.chosen_ is None:
            raise RuntimeError("fit must be called first")
        raw_actions = np.asarray(actions)
        if self.action_kind_ == "onehot":
            action_matrix, _kind, _values = _as_action_matrix(
                raw_actions, self.action_values_,
            )
        else:
            action_matrix = raw_actions.astype(float).reshape(
                len(raw_actions), -1,
            )
        latent = self.encode(np.asarray(state, dtype=float)[None, :])[0]
        for action in action_matrix:
            scaled = self._standardize_actions(action[None, :])[0]
            latent = _ridge_predict(self.chosen_.dynamics, np.concatenate([
                latent, scaled, [1.0],
            ])[None, :])[0]
        return self.decode(latent[None, :])[0]

    def diagnostics(self):
        if self.chosen_ is None:
            raise RuntimeError("fit must be called first")
        return {
            "mode": self.chosen_.mode,
            "dim": int(self.chosen_.dim),
            "score": float(self.chosen_.score),
            "per_horizon": {
                str(key): float(value)
                for key, value in self.chosen_.per_horizon.items()
            },
            "action_kind": self.action_kind_,
            "train_episodes": len(self._train_episodes),
            "val_episodes": len(self._val_episodes),
            "candidates": list(self.candidates_),
        }
