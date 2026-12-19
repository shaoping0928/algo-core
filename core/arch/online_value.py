"""Minimal per-step online value head for the continuous-stream protocol.

The forest field remains the slow, batch-consolidated predictor.  This module
adds a fast residual head that is updated from the TD error of every realized
decision, matching the old online-feedback design without retraining the forest
on every step.
"""
from __future__ import annotations

import numpy as np


class OnlineValueHead:
    """Linear TD head with a normalized per-step update."""

    def __init__(
        self,
        dim: int,
        *,
        learning_rate: float = 1e-3,
        l2: float = 1e-5,
        clip: float = 10.0,
        rms_decay: float = 0.99,
    ) -> None:
        self.dim = max(int(dim), 1)
        self.learning_rate = max(float(learning_rate), 1e-8)
        self.l2 = max(float(l2), 0.0)
        self.clip = max(float(clip), 1e-6)
        self.rms_decay = float(np.clip(rms_decay, 0.0, 0.9999))
        self.weights = np.zeros(self.dim, dtype=float)
        self.rms_sq = np.zeros(self.dim, dtype=float)
        self.bias = 0.0
        self.updates = 0
        self.last_error = 0.0

    def reset(self) -> None:
        self.weights.fill(0.0)
        self.rms_sq.fill(0.0)
        self.bias = 0.0
        self.updates = 0
        self.last_error = 0.0

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        if "rms_decay" not in self.__dict__:
            self.rms_decay = 0.99
        if "rms_sq" not in self.__dict__:
            self.rms_sq = np.zeros(self.dim, dtype=float)

    def predict(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        return states @ self.weights + self.bias

    def update(self, state: np.ndarray, error: float) -> float:
        x = np.asarray(state, dtype=float).reshape(-1)
        if x.size != self.dim:
            raise ValueError("state dimension does not match online head")
        error = float(np.clip(error, -self.clip, self.clip))
        x_sq = x * x
        self.rms_sq = (
            self.rms_decay * self.rms_sq + (1.0 - self.rms_decay) * x_sq
        )
        scale_sq = np.maximum(self.rms_sq, x_sq) + 1.0
        rate = self.learning_rate / (1.0 + float(np.sum(x_sq / scale_sq)))
        self.weights += rate * error * (x / scale_sq)
        self.bias += rate * error
        if self.l2 > 0.0:
            self.weights *= max(0.0, 1.0 - self.l2 * rate)
        self.updates += 1
        self.last_error = error
        return error


class OnlineResidualValue:
    """Legacy standalone adapter kept for compatibility.

    Production construction goes through ``ReadoutBank.enable_fast`` so the
    value/risk heads and the fast head share one feature space.  This class is
    retained only for callers that wrap an arbitrary base field directly.
    """

    def __init__(
        self,
        base,
        head: OnlineValueHead,
        *,
        scale: float = 0.5,
        gamma: float | None = None,
        residual_cap_abs: float = 1.0,
        residual_cap_frac: float = 0.05,
        gate: bool = False,
        gate_alpha: float = 0.02,
        gate_deadzone: float = 0.01,
        gate_warmup: int = 64,
        gate_cap_scale: float = 10.0,
        state_transform=None,
    ) -> None:
        self.base = base
        self.head = head
        self.scale = float(scale)
        self.gamma = float(
            gamma if gamma is not None
            else getattr(base, "value_gamma", 0.98)
        )
        self.residual_cap_abs = max(float(residual_cap_abs), 1e-6)
        self.residual_cap_frac = max(float(residual_cap_frac), 0.0)
        self.use_gate = bool(gate)
        self.gate_alpha = float(np.clip(gate_alpha, 1e-4, 0.5))
        self.gate_deadzone = max(float(gate_deadzone), 0.0)
        self.gate_warmup = max(int(gate_warmup), 0)
        self.gate_cap_scale = max(float(gate_cap_scale), 1.0)
        self.state_transform = state_transform
        self.advantage = 0.0
        self.gate_value = 0.0
        self.last_td_error = 0.0
        self.steps = 0
        self.clipped_values = 0
        self.residual_values = 0

    def _features(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        transform = self.state_transform
        if transform is None:
            return states
        out = np.asarray(transform(states), dtype=float)
        if out.ndim == 1:
            out = out[None, :]
        return out

    def predict_batch(self, states: np.ndarray):
        pain, value = self.base.predict_batch(states)
        value = np.asarray(value, dtype=float)
        raw = self.scale * self.head.predict(self._features(states))
        if self.use_gate:
            raw = self.gate_value * raw
            cap_scale = self.gate_cap_scale / max(self.gate_value, 1e-3)
        else:
            cap_scale = 1.0
        limit = np.maximum(
            self.residual_cap_abs,
            self.residual_cap_frac * np.abs(value),
        ) * cap_scale
        residual = np.clip(raw, -limit, limit)
        self.residual_values += int(len(residual))
        self.clipped_values += int(np.count_nonzero(np.abs(raw) > limit))
        return pain, value + residual

    def predict_risk_actions(self, states: np.ndarray):
        return self.base.predict_risk_actions(states)

    def fit(self, transitions):
        return self.base.fit(transitions)

    @property
    def read_only(self) -> bool:
        return bool(getattr(self.base, "read_only", False))

    @read_only.setter
    def read_only(self, value: bool) -> None:
        self.base.read_only = bool(value)

    def __setattr__(self, name, value):
        internal = {
            "base", "head", "scale", "gamma",
            "residual_cap_abs", "residual_cap_frac",
            "use_gate", "gate_alpha", "gate_deadzone",
            "gate_warmup", "gate_cap_scale", "state_transform",
            "advantage", "gate_value", "last_td_error", "steps",
            "clipped_values", "residual_values",
        }
        base = object.__getattribute__(self, "__dict__").get("base")
        if name in internal or base is None:
            object.__setattr__(self, name, value)
        else:
            setattr(base, name, value)

    def __getattr__(self, name):
        # During unpickling this attribute may be requested before ``base`` is
        # restored; never recurse into a missing attribute.
        base = object.__getattribute__(self, "__dict__").get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def _total_value(self, state_vector: np.ndarray) -> float:
        vector = np.asarray(state_vector, dtype=float).reshape(1, -1)
        _, value = self.predict_batch(vector)
        return float(value[0])

    def observe_transition(self, state, next_state, signal) -> float:
        """TD update for one realized decision; returns the pre-update error."""
        x = self._features(state.as_array()[None])[0]
        _, forest_current = self.base.predict_batch(state.as_array()[None])
        forest_current = float(forest_current[0])
        raw_head = self.scale * float(self.head.predict(x[None, :])[0])
        current = self._total_value(state.as_array())
        done = bool(
            getattr(signal, "done", False)
            or float(signal.pain) > 0.5
        )
        next_value = 0.0 if done else self._total_value(next_state.as_array())
        target = float(signal.dopamine) + self.gamma * next_value
        error = target - current
        self.head.update(x, error)
        self.last_td_error = float(error)
        self.steps += 1

        if self.use_gate:
            err_forest = abs(target - forest_current)
            err_online = abs(target - (forest_current + raw_head))
            scale = max(err_forest, 1e-6)
            advantage = float(np.clip(
                (err_forest - err_online) / scale, -1.0, 1.0,
            ))
            self.advantage = (
                (1.0 - self.gate_alpha) * self.advantage
                + self.gate_alpha * advantage
            )
            if self.steps >= self.gate_warmup:
                raw_gate = (
                    (self.advantage - self.gate_deadzone)
                    / max(0.1, 1.0 - self.gate_deadzone)
                )
                self.gate_value = float(np.clip(raw_gate, 0.0, 1.0))
        return float(error)

    def reset_head(self) -> None:
        """Clear the fast head at an episode boundary.

        The forest is the cross-episode memory; the online head is deliberately
        episode-local so a bad episode cannot bias the next one through drifting
        linear weights.
        """
        if hasattr(self.head, "reset"):
            self.head.reset()
        else:
            self.head.weights.fill(0.0)
            self.head.bias = 0.0
            self.head.updates = 0
            self.head.last_error = 0.0
        self.steps = 0
        self.last_td_error = 0.0
        self.clipped_values = 0
        self.residual_values = 0
        self.advantage = 0.0
        self.gate_value = 0.0

    def stats(self) -> dict:
        clip_rate = (
            float(self.clipped_values) / float(self.residual_values)
            if self.residual_values else 0.0
        )
        return {
            "steps": int(self.steps),
            "updates": int(self.head.updates),
            "weight_norm": float(np.linalg.norm(self.head.weights)),
            "bias": float(self.head.bias),
            "last_td_error": float(self.last_td_error),
            "scale": float(self.scale),
            "residual_cap_abs": float(self.residual_cap_abs),
            "residual_cap_frac": float(self.residual_cap_frac),
            "clip_rate": clip_rate,
            "gate": float(self.gate_value),
            "advantage": float(self.advantage),
        }
