"""Self-supervised value and terminal-risk heads.

The component consumes generic latent/observation vectors plus stream feedback
and optional terminal flags.  It never uses human labels:

* return-to-go is the discounted sum of the observed feedback channels;
* terminal risk is whether an observed terminal flag occurs within a horizon.

If the stream has no scalar feedback at all, the caller must supply an intrinsic
feedback channel (for example negative prediction error); the head itself does
not invent a task reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class OutcomeHeadConfig:
    value_ridge: float = 1e-2
    risk_ridge: float = 1e-2
    gamma: float = 0.99
    risk_horizons: tuple[int, ...] = (1, 5, 10, 20)
    logistic_steps: int = 25
    feature_mode: str = "linear"  # "linear" or "quadratic"


def _ridge_fit(X, Y, ridge):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + ridge * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _ridge_predict(model, X):
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _sigmoid(values):
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def _fit_logistic(X, y, ridge, steps):
    mean_x = X.mean(axis=0, keepdims=True)
    scale_x = X.std(axis=0, keepdims=True) + 1e-8
    Z = (X - mean_x) / scale_x
    Z = np.column_stack([Z, np.ones(len(Z))])
    weights = np.zeros(Z.shape[1])
    y = np.asarray(y, dtype=float)
    if y.size == 0 or np.all(y <= 0.0) or np.all(y >= 1.0):
        return {
            "mean": mean_x,
            "scale": scale_x,
            "weights": weights,
            "constant": float(np.clip(np.mean(y) if y.size else 0.0, 0.0, 1.0)),
            "degenerate": True,
        }
    for _step in range(max(int(steps), 1)):
        probability = _sigmoid(Z @ weights)
        gradient = Z.T @ (probability - y) / len(y)
        gradient[:-1] += ridge * weights[:-1]
        hessian = (
            Z.T @ (Z * (probability * (1.0 - probability))[:, None]) / len(y)
        )
        hessian[:-1, :-1] += ridge * np.eye(Z.shape[1] - 1)
        hessian += 1e-8 * np.eye(Z.shape[1])
        weights -= np.linalg.solve(hessian, gradient)
    return {
        "mean": mean_x,
        "scale": scale_x,
        "weights": weights,
        "constant": None,
        "degenerate": False,
    }


def _logistic_predict(model, X):
    if model["degenerate"]:
        return np.full(len(X), float(model["constant"]))
    Z = (X - model["mean"]) / model["scale"]
    Z = np.column_stack([Z, np.ones(len(Z))])
    return _sigmoid(Z @ model["weights"])


def return_to_go(feedback, episodes, gamma=0.99):
    """Discounted sum of observed feedback within each episode."""
    feedback = np.asarray(feedback, dtype=float)
    if feedback.ndim == 1:
        feedback = feedback[:, None]
    if feedback.ndim != 2:
        raise ValueError("feedback must be 1D or 2D")
    episodes = np.asarray(episodes)
    if len(episodes) != len(feedback):
        raise ValueError("feedback and episodes must have the same length")
    output = np.zeros_like(feedback)
    grouped: dict[int, list[int]] = {}
    for index, episode in enumerate(episodes):
        grouped.setdefault(int(episode), []).append(index)
    for indices in grouped.values():
        running = np.zeros(feedback.shape[1])
        for index in reversed(indices):
            running = feedback[index] + float(gamma) * running
            output[index] = running
    return output


def terminal_within(terminal, episodes, horizon):
    """Whether an observed terminal flag occurs in the next ``horizon`` steps."""
    terminal = np.asarray(terminal, dtype=float).reshape(-1)
    episodes = np.asarray(episodes)
    if len(episodes) != len(terminal):
        raise ValueError("terminal and episodes must have the same length")
    output = np.zeros(len(terminal), dtype=bool)
    grouped: dict[int, list[int]] = {}
    for index, episode in enumerate(episodes):
        grouped.setdefault(int(episode), []).append(index)
    for indices in grouped.values():
        for position, index in enumerate(indices):
            stop = min(len(indices), position + int(horizon))
            output[index] = bool(np.any(terminal[indices[position:stop]] > 0.5))
    return output


def _auc(scores, labels):
    labels = np.asarray(labels, dtype=float)
    positives = float(np.sum(labels > 0.5))
    negatives = float(len(labels) - positives)
    if positives <= 0.0 or negatives <= 0.0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    # Average ranks for ties.
    sorted_scores = np.asarray(scores)[order]
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        rank = (start + stop) / 2.0 + 1.0
        ranks[order[start:stop + 1]] = rank
        start = stop + 1
    positive_rank = float(np.sum(ranks[labels > 0.5]))
    return (positive_rank - positives * (positives + 1.0) / 2.0) / (
        positives * negatives
    )


class OutcomeHead:
    """Self-supervised return-to-go and terminal-risk heads."""

    def __init__(self, config: OutcomeHeadConfig | None = None):
        self.config = config or OutcomeHeadConfig()
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.value_model_ = None
        self.value_mean_: np.ndarray | None = None
        self.value_scale_: np.ndarray | None = None
        self.risk_models_: dict[int, dict] = {}
        self.risk_rates_: dict[int, float] = {}
        self.feedback_dim_: int = 0
        self._fitted = False

    def _expand(self, states):
        states = np.asarray(states, dtype=float)
        if self.config.feature_mode == "linear":
            return states
        if self.config.feature_mode != "quadratic":
            raise ValueError("feature_mode must be 'linear' or 'quadratic'")
        columns = [states]
        for first in range(states.shape[1]):
            for second in range(first, states.shape[1]):
                columns.append(
                    (states[:, first] * states[:, second])[:, None],
                )
        return np.column_stack(columns)

    def fit(self, states, feedback, episodes, terminal=None):
        states = self._expand(states)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        self.mean_ = states.mean(axis=0, keepdims=True)
        self.scale_ = states.std(axis=0, keepdims=True) + 1e-8
        xs = (states - self.mean_) / self.scale_
        targets = return_to_go(feedback, episodes, self.config.gamma)
        self.feedback_dim_ = int(targets.shape[1])
        self.value_mean_ = targets.mean(axis=0, keepdims=True)
        self.value_scale_ = targets.std(axis=0, keepdims=True) + 1e-8
        self.value_model_ = _ridge_fit(
            xs, (targets - self.value_mean_) / self.value_scale_,
            self.config.value_ridge,
        )
        self.risk_models_ = {}
        self.risk_rates_ = {}
        if terminal is not None:
            for horizon in self.config.risk_horizons:
                labels = terminal_within(terminal, episodes, horizon)
                self.risk_rates_[horizon] = float(np.mean(labels))
                self.risk_models_[horizon] = _fit_logistic(
                    xs, labels, self.config.risk_ridge,
                    self.config.logistic_steps,
                )
        self._fitted = True
        return self

    def predict_value(self, states):
        if not self._fitted:
            raise RuntimeError("fit must be called first")
        xs = (self._expand(states) - self.mean_) / self.scale_
        normalized = _ridge_predict(self.value_model_, xs)
        return normalized * self.value_scale_ + self.value_mean_

    def predict_risk(self, states, horizon):
        if not self._fitted:
            raise RuntimeError("fit must be called first")
        if int(horizon) not in self.risk_models_:
            raise ValueError("risk horizon was not fitted: %s" % horizon)
        xs = (self._expand(states) - self.mean_) / self.scale_
        return _logistic_predict(self.risk_models_[int(horizon)], xs)

    def diagnostics(self):
        if not self._fitted:
            raise RuntimeError("fit must be called first")
        return {
            "feedback_dim": int(self.feedback_dim_),
            "feature_mode": self.config.feature_mode,
            "feature_dim": int(self.mean_.shape[1]),
            "gamma": float(self.config.gamma),
            "risk_horizons": sorted(self.risk_models_),
            "risk_positive_rates": {
                str(key): float(value)
                for key, value in sorted(self.risk_rates_.items())
            },
            "risk_degenerate": {
                str(key): bool(model["degenerate"])
                for key, model in sorted(self.risk_models_.items())
            },
        }


def value_report(prediction, target):
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if target.ndim == 1:
        target = target[:, None]
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    var = np.var(target, axis=0) + 1e-8
    per_dim = np.mean((prediction - target) ** 2, axis=0) / var
    baseline = np.mean((target - target.mean(axis=0, keepdims=True)) ** 2, axis=0) / var
    correlations = []
    for dim in range(target.shape[1]):
        if np.std(prediction[:, dim]) < 1e-8 or np.std(target[:, dim]) < 1e-8:
            correlations.append(0.0)
        else:
            correlations.append(float(np.corrcoef(
                prediction[:, dim], target[:, dim],
            )[0, 1]))
    return {
        "n": int(len(target)),
        "nmse": float(np.mean(per_dim)),
        "mean_baseline_nmse": float(np.mean(baseline)),
        "per_dim": [float(item) for item in per_dim],
        "correlation": [float(item) for item in correlations],
    }


def risk_report(prediction, labels):
    prediction = np.asarray(prediction, dtype=float)
    labels = np.asarray(labels, dtype=float)
    return {
        "n": int(len(labels)),
        "positive_rate": float(np.mean(labels)) if len(labels) else 0.0,
        "auc": _auc(prediction, labels),
        "brier": float(np.mean((prediction - labels) ** 2)) if len(labels) else None,
        "mean_prediction": float(np.mean(prediction)) if len(prediction) else None,
    }
