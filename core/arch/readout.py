"""Canonical value/risk readout bank.

The planner and loop consume one readout object, not the concrete forest field.
``LocalForestValue`` remains an implementation detail behind the bank.  A shared
feature provider (state/node/region/edge) can be plugged in without changing the
decision layer; value and risk are sibling heads over the same features.
"""
from __future__ import annotations

from collections import deque
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from .types import State, StateTransition


class _RiskForecast(NamedTuple):
    """Two predictions issued before the arrival label can affect either head."""

    base: float
    candidate: float
    predicted: float


class ArrivalFeedback:
    """Episode-local labels in the same arrival coordinates as TargetBuilder."""

    def __init__(self, bank, *, calibrate=False):
        self.bank = bank
        self.calibrate = calibrate
        self.version = bank.fast_risk_version
        self.previous = None
        self.risk = deque()

    def observe(self, arrival, signal):
        bank = self.bank
        if bank.read_only and not self.calibrate:
            return 0.
        if self.version != bank.fast_risk_version:
            # A refit, reset or update outside this stream invalidates its pending labels.
            self.risk.clear()
            self.previous = None
        x = bank._states(arrival.as_array(), bank._snapshot(arrival))[0].copy()
        # Issue before settling even the oldest pending label. In particular,
        # flushing an episode cannot teach one forecast from another's answer.
        issued = bank._issue_risk(x) if bank.fast_risk_head is not None else None
        horizon = (bank.fast_risk_head is not None and
                   getattr(bank.field, "effective_risk_target", "horizon") == "horizon")
        error = 0.
        if horizon:
            self.risk.append((x, float(signal.pain), issued))
            while self.risk and (signal.done or len(self.risk) >= bank.field.pain_horizon):
                target = max(pain for _, pain, _ in self.risk)
                features, own_pain, forecast = self.risk.popleft()
                error = bank._update_risk(features, target, forecast=forecast,
                                          positive=own_pain > 0., calibrate=self.calibrate)
        if not horizon or (bank.fast_head is not None and not self.calibrate):
            if self.previous is not None:
                before, incoming, forecast = self.previous
                error = bank._update_td(before, x, incoming, risk=not horizon,
                                        forecast=forecast, successor=issued, calibrate=self.calibrate)
            if signal.done:
                error = bank._update_td(x, None, signal, risk=not horizon,
                                        forecast=issued, calibrate=self.calibrate)
                self.previous = None
            else:
                self.previous = (x, signal, issued)
        self.version = bank.fast_risk_version
        return error


@runtime_checkable
class FeatureProvider(Protocol):
    def transform(self, state: State) -> np.ndarray:
        ...

    def fit(self, transitions) -> None:
        ...


@runtime_checkable
class ValueHead(Protocol):
    def predict(self, states: np.ndarray) -> np.ndarray:
        ...


@runtime_checkable
class RiskHead(Protocol):
    def predict(self, states: np.ndarray) -> np.ndarray:
        ...

    def predict_actions(self, states: np.ndarray) -> np.ndarray:
        ...


class _FieldValueHead:
    def __init__(self, bank) -> None:
        self.bank = bank

    def predict(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(self.bank.predict_batch(states)[1], dtype=float)


class _FieldRiskHead:
    def __init__(self, bank) -> None:
        self.bank = bank

    def predict(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(self.bank.predict_batch(states)[0], dtype=float)

    def predict_actions(self, states: np.ndarray) -> np.ndarray:
        return self.bank.predict_risk_actions(states)


class ReadoutBank:
    """One readout over shared features with sibling value/risk heads."""

    def __init__(
        self,
        field,
        feature_provider=None,
        node_bank=None,
        feature_extractor=None,
        target_builder=None,
        risk_pain_weight: float = 1.0,
        risk_uncertainty_weight: float = 0.05,
        risk_error_weight: float = 0.0,
        risk_value_weight: float = 0.0,
        risk_ensemble_uncertainty_weight: float = 0.0,
        value_uncertainty_bonus: float = 0.0,
    ) -> None:
        self.field = field
        self.feature_provider = feature_provider
        self.feature_dim = (
            int(feature_provider.dim)
            if feature_provider is not None else None
        )
        self.node_bank = node_bank
        self.feature_extractor = feature_extractor
        self.target_builder = target_builder
        self.risk_pain_weight = float(risk_pain_weight)
        self.risk_uncertainty_weight = float(risk_uncertainty_weight)
        self.risk_error_weight = float(risk_error_weight)
        self.risk_value_weight = float(risk_value_weight)
        self.risk_ensemble_uncertainty_weight = float(
            risk_ensemble_uncertainty_weight,
        )
        self.value_uncertainty_bonus = float(value_uncertainty_bonus)
        self.fast_head = None
        self.fast_scale = 0.5
        self.fast_gamma = float(getattr(field, "value_gamma", 0.98))
        self.fast_cap_abs = 1.0
        self.fast_cap_frac = 0.05
        self.fast_use_gate = False
        self.fast_gate_alpha = 0.02
        self.fast_gate_deadzone = 0.01
        self.fast_gate_warmup = 64
        self.fast_gate_cap_scale = 10.0
        self.fast_advantage = 0.0
        self.fast_gate_value = 0.0
        self.fast_steps = 0
        self.fast_last_error = 0.0
        self.fast_clipped = 0
        self.fast_residuals = 0
        self.fast_risk_head = None
        self.fast_risk_scale = 0.5
        self.fast_risk_gamma = float(getattr(field, "pain_gamma", 0.8))
        self.fast_risk_cap_abs = 0.5
        self.fast_risk_cap_frac = 0.5
        self.fast_risk_use_gate = False
        self.fast_risk_gate_alpha = 0.02
        self.fast_risk_gate_deadzone = 0.05
        self.fast_risk_gate_warmup = 64
        self.fast_risk_gate_min_positive = 2
        self.fast_risk_residual_deadzone = 0.0
        self.fast_risk_control_review = False
        self.fast_risk_version = 0
        self.clear_fast_risk_evidence()
        self.fast_risk_steps = 0
        self.fast_risk_last_error = 0.0
        self.fast_risk_clipped = 0
        self.fast_risk_residuals = 0
        self.value_head = _FieldValueHead(self)
        self.risk_head = _FieldRiskHead(self)
        self.memory_readout = None
        self.memory_scale = 1.0
        self.memory_allowed_spaces = None

    def enable_fast_risk(
        self,
        head,
        *,
        scale: float = 0.5,
        gamma: float | None = None,
        residual_cap_abs: float = 0.5,
        residual_cap_frac: float = 0.5,
        gate: bool | None = None,
        gate_alpha: float = 0.02,
        gate_deadzone: float = 0.05,
        gate_warmup: int = 64,
        gate_min_positive: int = 2,
        residual_deadzone: float = 0.0,
        control_review: bool | None = None,
    ) -> None:
        """Attach an online fast residual head for the risk/pain channel."""
        head_dim = getattr(head, "dim", None)
        if (
            head_dim is not None
            and self.feature_dim is not None
            and int(head_dim) != int(self.feature_dim)
        ):
            raise ValueError(
                f"fast risk head dim {head_dim} != feature_dim {self.feature_dim}"
            )
        self.fast_risk_head = head
        self.fast_risk_scale = float(scale)
        self.fast_risk_gamma = (
            float(getattr(self.field, "pain_gamma", 0.8))
            if gamma is None else float(gamma)
        )
        self.fast_risk_cap_abs = max(float(residual_cap_abs), 1e-6)
        self.fast_risk_cap_frac = max(float(residual_cap_frac), 0.0)
        if gate is not None:
            self.fast_risk_use_gate = bool(gate)
        self.fast_risk_gate_alpha = float(np.clip(gate_alpha, 1e-4, 0.5))
        self.fast_risk_gate_deadzone = max(float(gate_deadzone), 0.0)
        self.fast_risk_gate_warmup = max(int(gate_warmup), 0)
        self.fast_risk_gate_min_positive = max(int(gate_min_positive), 0)
        self.fast_risk_residual_deadzone = max(float(residual_deadzone), 0.0)
        if control_review is not None:
            self.fast_risk_control_review = bool(control_review)
        self._advance_risk_version(refit=True)

    def _revoke_risk_control(self):
        self.fast_risk_approved_version = None
        self.fast_risk_trial_version = None
        self.fast_risk_intervened = False

    def clear_fast_risk_evidence(self):
        """Clear validation against the current baseline without unlearning the head."""
        self._revoke_risk_control()
        self.fast_risk_evidence_steps = 0
        self.fast_risk_base_mse = 0.0
        self.fast_risk_cand_mse = 0.0
        self.fast_risk_positive_steps = 0
        self.fast_risk_advantage = 0.0
        self.fast_risk_gate_value = 0.0

    def _advance_risk_version(self, *, refit=False):
        self.fast_risk_version += 1
        if refit:
            self.clear_fast_risk_evidence()
        else:
            # Online predictions accumulate prequential evidence within one fit.
            # Action authority, however, is for one frozen set of weights only.
            self._revoke_risk_control()

    def adopt_fast_risk_evidence(self, frozen):
        """Import predictive evidence only from a frozen view of this head."""
        if (self.fast_risk_head is None or self.fast_risk_head is not frozen.fast_risk_head
                or self.fast_risk_version != frozen.fast_risk_version):
            raise ValueError("fast risk evidence belongs to a different model version")
        self._revoke_risk_control()
        self.fast_risk_evidence_steps = frozen.fast_risk_evidence_steps
        self.fast_risk_base_mse = frozen.fast_risk_base_mse
        self.fast_risk_cand_mse = frozen.fast_risk_cand_mse
        self.fast_risk_positive_steps = frozen.fast_risk_positive_steps
        self.fast_risk_advantage = frozen.fast_risk_advantage
        self.fast_risk_gate_value = frozen.fast_risk_gate_value

    def fast_risk_control_allowed(self):
        """Check predictive admission separately from permission to affect a plan."""
        if self.fast_risk_head is None or (self.fast_risk_use_gate and self.fast_risk_gate_value <= 0.):
            return False
        return (not self.fast_risk_control_review
                or self.fast_risk_trial_version == self.fast_risk_version
                or self.fast_risk_approved_version == self.fast_risk_version)

    def enable_fast(
        self,
        head,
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
    ) -> None:
        self.fast_head = head
        self.fast_scale = float(scale)
        self.fast_gamma = float(
            gamma if gamma is not None
            else getattr(self.field, "value_gamma", 0.98)
        )
        self.fast_cap_abs = max(float(residual_cap_abs), 1e-6)
        self.fast_cap_frac = max(float(residual_cap_frac), 0.0)
        self.fast_use_gate = bool(gate)
        self.fast_gate_alpha = float(np.clip(gate_alpha, 1e-4, 0.5))
        self.fast_gate_deadzone = max(float(gate_deadzone), 0.0)
        self.fast_gate_warmup = max(int(gate_warmup), 0)
        self.fast_gate_cap_scale = max(float(gate_cap_scale), 1.0)

    def enable_memory_readout(
        self, readout, *, scale: float = 1.0, allowed_spaces=None,
    ) -> None:
        """Attach an opt-in support-gated memory residual.

        ``readout`` must expose ``read(key, *, context, before)`` and return
        an object with ``gate``, ``value`` and ``pain``.  Keys are supplied per
        call to ``input_batch`` / ``decision_batch``; without keys the readout
        is not used.  ``allowed_spaces`` can restrict direct injection to
        selected key spaces (for example ``("focus",)``).
        """
        if allowed_spaces is not None:
            allowed = tuple(str(space) for space in allowed_spaces)
            space = getattr(readout, "space", None)
            if space not in allowed:
                raise ValueError(
                    "memory readout space %r is not allowed: %r"
                    % (space, allowed)
                )
            self.memory_allowed_spaces = allowed
        else:
            self.memory_allowed_spaces = None
        self.memory_readout = readout
        self.memory_scale = max(float(scale), 0.0)

    def _memory_residual(
        self,
        states: np.ndarray,
        keys,
        *,
        context=None,
        before=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros(len(states), dtype=float)
        pains = np.zeros(len(states), dtype=float)
        if self.memory_readout is None or keys is None:
            return values, pains
        keys = list(keys)
        if len(keys) != len(states):
            raise ValueError("memory_keys must have one entry per state")
        if any(np.isscalar(key) for key in keys):
            raise ValueError("memory_keys must contain vectors, not scalars")
        for index, key in enumerate(keys):
            if key is None:
                continue
            result = self.memory_readout.read(
                key, context=context, before=before,
            )
            values[index] = float(result.gate) * float(result.value)
            pains[index] = float(result.gate) * float(result.pain)
        return self.memory_scale * values, self.memory_scale * pains

    def _fast_residual(
        self, features: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        head = self.fast_head
        if head is None:
            return np.zeros(len(features), dtype=float), 1.0
        fast_in = self._mask_fast_features(features)
        raw = self.fast_scale * np.asarray(head.predict(fast_in), dtype=float)
        if self.fast_use_gate:
            raw = self.fast_gate_value * raw
            cap_scale = self.fast_gate_cap_scale / max(
                self.fast_gate_value, 1e-3,
            )
        else:
            cap_scale = 1.0
        return raw, cap_scale

    def _mask_fast_features(self, features: np.ndarray) -> np.ndarray:
        if (
            self.feature_extractor is None
            or self.feature_extractor.keep_cols is None
        ):
            return features
        keep = {int(c) for c in self.feature_extractor.keep_cols if 0 <= int(c) < features.shape[1]}
        if len(keep) == features.shape[1]:
            return features
        masked = np.asarray(features, dtype=float).copy()
        for col in range(masked.shape[1]):
            if col not in keep:
                masked[:, col] = 0.0
        return masked

    def _fast_risk_residual(
        self, features: np.ndarray, base_pain: np.ndarray, *, apply_gate: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = self.fast_risk_scale * np.asarray(
            self.fast_risk_head.predict(features), dtype=float,
        )
        if self.fast_risk_residual_deadzone > 0.0:
            dz = self.fast_risk_residual_deadzone
            raw = np.sign(raw) * np.maximum(np.abs(raw) - dz, 0.0)
        limit = np.maximum(
            self.fast_risk_cap_abs,
            self.fast_risk_cap_frac * np.abs(base_pain),
        )
        candidate = np.clip(base_pain + np.clip(raw, -limit, limit), 0.0, 1.5)
        delta = candidate - base_pain
        if apply_gate and self.fast_risk_use_gate:
            delta *= self.fast_risk_gate_value
        return delta, raw, limit

    def _issue_risk(self, features):
        feat = features[None, :]
        base = np.asarray(self.field.predict_batch(feat)[0], dtype=float)
        delta, _, _ = self._fast_risk_residual(feat, base, apply_gate=False)
        gate = self.fast_risk_gate_value if self.fast_risk_use_gate else 1.0
        return _RiskForecast(float(base[0]), float(base[0] + delta[0]),
                             float(base[0] + gate * delta[0]))

    def _predict_features(
        self, features: np.ndarray, *, count: bool = False, decision: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        pain, base = self.field.predict_batch(features)
        permitted = (self.fast_risk_control_allowed() if decision else
                     self.fast_risk_head is not None and
                     (not self.fast_risk_use_gate or self.fast_risk_gate_value > 0.))
        if permitted:
            pain = np.asarray(pain, dtype=float)
            risk_residual, raw_risk, risk_limit = self._fast_risk_residual(
                features, pain, apply_gate=True,
            )
            if count:
                self.fast_risk_residuals += int(len(risk_residual))
                self.fast_risk_clipped += int(
                    np.count_nonzero(np.abs(raw_risk) > risk_limit)
                )
            pain = pain + risk_residual
            if decision and np.any(risk_residual):
                self.fast_risk_intervened = True
        if self.fast_head is None:
            return pain, base
        base = np.asarray(base, dtype=float)
        raw, cap_scale = self._fast_residual(features)
        limit = np.maximum(
            self.fast_cap_abs,
            self.fast_cap_frac * np.abs(base),
        ) * cap_scale
        residual = np.clip(raw, -limit, limit)
        if count:
            self.fast_residuals += int(len(residual))
            self.fast_clipped += int(
                np.count_nonzero(np.abs(raw) > limit)
            )
        return pain, base + residual

    def _total_value_from_features(self, features: np.ndarray) -> float:
        _, value = self._predict_features(features, count=True)
        return float(value[0])

    def _risk_from_inputs(
        self,
        pain: np.ndarray,
        value: np.ndarray,
        states: np.ndarray | None = None,
        circuits=None,
    ) -> np.ndarray:
        """Compose the risk input node from pain plus runtime uncertainty."""
        pain = np.asarray(pain, dtype=float)
        value = np.asarray(value, dtype=float)
        risk = self.risk_pain_weight * pain
        if self.fast_head is not None:
            steps = max(int(self.fast_steps), 0)
            uncertainty = 1.0 / np.sqrt(1.0 + float(steps))
            error = min(abs(float(self.fast_last_error)), 1.0)
            risk = (
                risk
                + self.risk_uncertainty_weight * uncertainty
                + self.risk_error_weight * error
            )
        if self.risk_ensemble_uncertainty_weight > 0.0 and states is not None:
            std_fn = getattr(self.field, "predict_ensemble_std", None)
            if callable(std_fn):
                encoded = self._states(states, circuits)
                ensemble_std = np.asarray(std_fn(encoded), dtype=float).reshape(-1)
                risk = risk + self.risk_ensemble_uncertainty_weight * ensemble_std
        if self.risk_value_weight != 0.0:
            risk = risk + self.risk_value_weight * np.maximum(-value, 0.0)
        return np.clip(risk, 0.0, 1.5)

    def input_batch(
        self, states: np.ndarray, pain=None, *, circuits=None,
        memory_keys=None, memory_context=None, memory_before=None,
    ) -> dict:
        """Return the three built-in input-node values for a state batch.

        ``memory_keys`` is an optional per-state sequence of query keys.  When
        a memory readout is attached, its gated value/pain residual is added
        before the risk input is composed.  Without keys the readout is not
        used.
        """
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        if self.fast_risk_control_review:
            pain_pred, value = self._predict_features(
                self._states(states, circuits), count=True, decision=True,
            )
        else:
            pain_pred, value = self.predict_batch(states, circuits=circuits)
        value = np.asarray(value, dtype=float).reshape(-1)
        if self.value_uncertainty_bonus > 0.0 and (not self.read_only or getattr(self, "_shadow_explore", False)):
            std_fn = getattr(self.field, "predict_value_ensemble_std", None)
            if not callable(std_fn):
                std_fn = getattr(self.field, "predict_ensemble_std", None)
            if callable(std_fn):
                encoded = self._states(states, circuits)
                value_std = np.asarray(std_fn(encoded), dtype=float).reshape(-1)
                value = value + self.value_uncertainty_bonus * value_std
        pain_arr = (
            np.asarray(pain_pred, dtype=float).reshape(-1)
            if pain is None
            else np.asarray(pain, dtype=float).reshape(-1)
        )
        if pain_arr.size != len(states):
            raise ValueError("pain override must have one entry per state")
        if self.memory_readout is not None and memory_keys is not None:
            memory_value, memory_pain = self._memory_residual(
                states, memory_keys,
                context=memory_context, before=memory_before,
            )
            value = value + memory_value
            pain_arr = pain_arr + memory_pain
        return {
            "pain": pain_arr,
            "value": value,
            "risk": self._risk_from_inputs(pain_arr, value, states=states, circuits=circuits),
        }

    def shadow_readout(self):
        """Keep exploration scoring while excluding shadow rule uses and counts."""
        from copy import copy
        view = copy(self)
        view._shadow_explore = not self.read_only
        if hasattr(self.field, "read_only"):
            view.field = copy(self.field)
            view.field.read_only = True
        return view

    def decision_batch(
        self, states: np.ndarray, *, circuits=None,
        memory_keys=None, memory_context=None, memory_before=None,
    ):
        """Planner-facing ``(risk, value)`` from the built-in input nodes."""
        inputs = self.input_batch(
            states, circuits=circuits, memory_keys=memory_keys,
            memory_context=memory_context, memory_before=memory_before,
        )
        return inputs["risk"], inputs["value"]

    def input_values(self, state) -> dict:
        if self.node_bank is None:
            return {}
        return self.node_bank.input_values(state)

    def annotate_state(self, state, signal=None):
        """Attach pain/value/risk input-node values to a state.

        ``pain`` is the world input: the realized signal pain (zero when no
        signal is supplied).  ``risk`` still uses the predicted pain field so a
        painless state can remain risky.  Imagined planner states have no world
        signal; there ``input_batch`` treats predicted pain as their pain input.
        """
        if self.node_bank is None:
            return state
        circuits = self._snapshot(state)
        inputs = self.input_batch(state.as_array()[None], circuits=circuits)
        world_pain = (
            0.0 if signal is None else max(float(signal.pain), 0.0)
        )
        risk_pain = np.maximum(
            inputs["pain"], np.asarray([world_pain], dtype=float),
        )
        risk = self._risk_from_inputs(
            risk_pain, inputs["value"], states=state.as_array()[None], circuits=circuits,
        )
        values = {
            "pain": float(world_pain),
            "value": float(inputs["value"][0]),
            "risk": float(risk[0]),
        }
        return self.node_bank.annotate_inputs(state, values)

    def arrival_feedback(self, *, calibrate=False):
        """Calibrate only on a frozen review view, without updating either head."""
        if calibrate:
            if self.fast_risk_head is None:
                raise ValueError("risk calibration requires a fast risk head")
            return ArrivalFeedback(self, calibrate=True)
        if self.read_only or (self.fast_head is None and self.fast_risk_head is None):
            return None
        return ArrivalFeedback(self)

    def observe_transition(self, state, next_state, signal) -> float:
        """Explicit TD pair. The signal belongs to the first state."""
        if self.read_only or (self.fast_head is None and self.fast_risk_head is None):
            return 0.0
        state_vec = np.asarray(state.as_array(), dtype=float).reshape(1, -1)
        next_vec = np.asarray(next_state.as_array(), dtype=float).reshape(1, -1)
        features = self._states(state_vec, self._snapshot(state))[0]
        next_features = self._states(next_vec, self._snapshot(next_state))[0]
        return self._update_td(features, next_features, signal)

    def _observe_risk_evidence(self, forecast, target, positive):
        base_err = (target - forecast.base) ** 2
        cand_err = (target - forecast.candidate) ** 2
        alpha = self.fast_risk_gate_alpha if self.fast_risk_evidence_steps else 1.0
        self.fast_risk_base_mse += alpha * (base_err - self.fast_risk_base_mse)
        self.fast_risk_cand_mse += alpha * (cand_err - self.fast_risk_cand_mse)
        self.fast_risk_evidence_steps += 1
        # A pain label may back up through many windows or TD targets. Only
        # its own arrival is evidence of another actual positive event.
        self.fast_risk_positive_steps += int(positive)
        denom = max(self.fast_risk_base_mse, self.fast_risk_cand_mse, 1e-6)
        self.fast_risk_advantage = float(np.clip(
            (self.fast_risk_base_mse - self.fast_risk_cand_mse) / denom, -1.0, 1.0,
        ))
        if (self.fast_risk_evidence_steps >= self.fast_risk_gate_warmup
                and self.fast_risk_positive_steps >= self.fast_risk_gate_min_positive):
            raw_gate = (
                (self.fast_risk_advantage - self.fast_risk_gate_deadzone)
                / max(0.1, 1.0 - self.fast_risk_gate_deadzone)
            )
            self.fast_risk_gate_value = float(np.clip(raw_gate, 0.0, 1.0))
        else:
            self.fast_risk_gate_value = 0.0

    def _update_risk(self, features, target, *, forecast, positive, calibrate=False):
        target = float(target)
        if self.fast_risk_use_gate or calibrate:
            self._observe_risk_evidence(forecast, target, positive)
        error = target - forecast.candidate
        if not calibrate:
            self.fast_risk_head.update(features, error)
            self.fast_risk_steps += 1
            self.fast_risk_last_error = error
            self._advance_risk_version()
        return error

    def _update_td(self, features, next_features, signal, *, risk=True,
                   forecast=None, successor=None, calibrate=False):
        done = bool(signal.done)
        pain_error = 0.0
        if risk and self.fast_risk_head is not None:
            if forecast is None:
                forecast = self._issue_risk(features)
            if not done and successor is None:
                successor = self._issue_risk(next_features)
            next_pain = 0.0 if done else successor.predicted
            pain_target = float(np.clip(
                max(float(signal.pain), 0.0) + self.fast_risk_gamma * next_pain, 0.0, 1.5,
            ))
            pain_error = self._update_risk(features, pain_target, forecast=forecast,
                                           positive=signal.pain > 0., calibrate=calibrate)
        if calibrate or self.fast_head is None:
            return float(pain_error)
        _, forest_current = self.field.predict_batch(features[None, :])
        forest_current = float(forest_current[0])
        raw_head = self.fast_scale * float(
            self.fast_head.predict(self._mask_fast_features(features[None, :]))[0]
        )
        current = self._total_value_from_features(features[None, :])
        next_value = (
            0.0 if done
            else self._total_value_from_features(next_features[None, :])
        )
        target = float(signal.dopamine) + self.fast_gamma * next_value
        error = target - current
        self.fast_head.update(
            self._mask_fast_features(features[None, :])[0], error,
        )
        self.fast_steps += 1
        self.fast_last_error = float(error)
        if self.fast_use_gate:
            err_forest = abs(target - forest_current)
            err_online = abs(target - (forest_current + raw_head))
            scale = max(err_forest, 1e-6)
            advantage = float(np.clip(
                (err_forest - err_online) / scale, -1.0, 1.0,
            ))
            self.fast_advantage = (
                (1.0 - self.fast_gate_alpha) * self.fast_advantage
                + self.fast_gate_alpha * advantage
            )
            if self.fast_steps >= self.fast_gate_warmup:
                raw_gate = (
                    (self.fast_advantage - self.fast_gate_deadzone)
                    / max(0.1, 1.0 - self.fast_gate_deadzone)
                )
                self.fast_gate_value = float(np.clip(raw_gate, 0.0, 1.0))
        return float(error)

    def reset_head(self) -> None:
        if self.fast_head is not None:
            if hasattr(self.fast_head, "reset"):
                self.fast_head.reset()
            else:
                self.fast_head.weights.fill(0.0)
                self.fast_head.bias = 0.0
                self.fast_head.updates = 0
                self.fast_head.last_error = 0.0
            self.fast_steps = 0
            self.fast_advantage = 0.0
            self.fast_gate_value = 0.0
            self.fast_last_error = 0.0
            self.fast_clipped = 0
            self.fast_residuals = 0
        if self.fast_risk_head is not None:
            if hasattr(self.fast_risk_head, "reset"):
                self.fast_risk_head.reset()
            else:
                self.fast_risk_head.weights.fill(0.0)
                self.fast_risk_head.bias = 0.0
                self.fast_risk_head.updates = 0
                self.fast_risk_head.last_error = 0.0
            self._advance_risk_version(refit=True)
            self.fast_risk_steps = 0
            self.fast_risk_last_error = 0.0
            self.fast_risk_clipped = 0
            self.fast_risk_residuals = 0

    def stats(self) -> dict:
        if self.fast_head is None and self.fast_risk_head is None:
            return {"fast": False}
        result = {"fast": self.fast_head is not None}
        if self.fast_head is not None:
            clip_rate = (
                float(self.fast_clipped) / float(self.fast_residuals)
                if self.fast_residuals else 0.0
            )
            result.update({
                "steps": int(self.fast_steps),
                "updates": int(self.fast_head.updates),
                "weight_norm": float(np.linalg.norm(self.fast_head.weights)),
                "bias": float(self.fast_head.bias),
                "last_td_error": float(self.fast_last_error),
                "scale": float(self.fast_scale),
                "residual_cap_abs": float(self.fast_cap_abs),
                "residual_cap_frac": float(self.fast_cap_frac),
                "gate": float(self.fast_gate_value),
                "advantage": float(self.fast_advantage),
                "clip_rate": clip_rate,
            })
        if self.fast_risk_head is not None:
            risk_clip_rate = (
                float(self.fast_risk_clipped) / float(self.fast_risk_residuals)
                if self.fast_risk_residuals else 0.0
            )
            result.update({
                "fast_risk": True,
                "fast_risk_steps": int(self.fast_risk_steps),
                "fast_risk_evidence_steps": int(self.fast_risk_evidence_steps),
                "fast_risk_version": self.fast_risk_version,
                "fast_risk_control_allowed": self.fast_risk_control_allowed(),
                "fast_risk_updates": int(self.fast_risk_head.updates),
                "fast_risk_last_td_error": float(self.fast_risk_last_error),
                "fast_risk_clip_rate": risk_clip_rate,
                "fast_risk_gate": float(self.fast_risk_gate_value),
                "fast_risk_advantage": float(self.fast_risk_advantage),
                "fast_risk_positive_steps": int(self.fast_risk_positive_steps),
                "fast_risk_base_mse": float(self.fast_risk_base_mse),
                "fast_risk_cand_mse": float(self.fast_risk_cand_mse),
            })
        return result

    def _snapshot(self, state):
        if getattr(self.feature_provider, "circuit_features", 0):
            return self.feature_provider.snapshot_batch([state])
        return None

    def _states(self, states: np.ndarray, circuits=None) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        provider = self.feature_provider
        if provider is None:
            return states
        transform_batch = getattr(provider, "transform_batch", None)
        if callable(transform_batch):
            batch = transform_batch(states) if circuits is None else transform_batch(states, circuits=circuits)
            out = np.asarray(batch, dtype=float)
            if out.ndim == 1:
                out = out[None, :]
            return out
        rows = [
            np.asarray(provider.transform(State(row)), dtype=float).reshape(-1)
            for row in states
        ]
        return np.stack(rows) if rows else np.zeros((0, self.feature_dim))

    def _transitions(self, transitions):
        rows = list(transitions)
        provider = self.feature_provider
        if provider is None:
            return rows
        encoded = []
        for row in rows:
            state = row.state
            next_state = row.next_state
            state_vec = np.asarray(
                provider.transform(state), dtype=float,
            ).reshape(-1)
            next_vec = np.asarray(
                provider.transform(next_state), dtype=float,
            ).reshape(-1)
            encoded.append(StateTransition(
                state=State(
                    state_vec,
                    info=dict(state.info),
                    node_ids=np.zeros(state_vec.size, dtype=int),
                    observed_mask=np.ones(state_vec.size, dtype=bool),
                ),
                action=int(row.action),
                next_state=State(
                    next_vec,
                    info=dict(next_state.info),
                    node_ids=np.zeros(next_vec.size, dtype=int),
                    observed_mask=np.ones(next_vec.size, dtype=bool),
                ),
                signal=row.signal,
                episode=int(row.episode),
                step=int(row.step),
                prediction_error=float(row.prediction_error),
                node_error=np.asarray(row.node_error, dtype=float).copy(),
                history=np.asarray(row.history, dtype=float).copy(),
            ))
        return encoded

    def predict_batch(self, states: np.ndarray, *, circuits=None):
        return self._predict_features(self._states(states, circuits), count=True)

    def predict_risk_actions(self, states: np.ndarray, *, circuits=None):
        return self.field.predict_risk_actions(self._states(states, circuits))

    def fit(self, transitions):
        rows = list(transitions)
        if self.fast_risk_head is not None:
            # Even a failed fit can have changed the feature provider.
            self._advance_risk_version(refit=True)
        bootstrap = (self.target_builder is not None and
                     getattr(self.field, "value_target", None) == "mc" and
                     getattr(self.field, "value_td_truncated", None) == "bootstrap")
        prior = None
        if bootstrap and self.field._snapshots:
            from .targets import contiguous_spans
            prior = self.field.frozen_tails(contiguous_spans(rows), self.feature_provider)
        if self.feature_provider is not None:
            self.feature_provider.fit(rows)
        encoded = self._transitions(rows)
        if not encoded:
            return self.field.fit(encoded)
        fit_features = True
        if self.feature_extractor is not None:
            self.feature_extractor.fit(encoded)
            fit_features = False
        if self.target_builder is not None:
            built = self.target_builder.build(encoded)
            if bootstrap:
                self.field.mc_tails = built.bootstrap_open_mc(self.field.value_gamma, prior)
            return self.field.fit(
                encoded, targets=built, fit_features=fit_features,
            )
        if not fit_features:
            return self.field.fit(encoded, fit_features=False)
        return self.field.fit(encoded)

    @property
    def read_only(self) -> bool:
        return bool(getattr(self.field, "read_only", False))

    @read_only.setter
    def read_only(self, value: bool) -> None:
        self.field.read_only = bool(value)

    def __setattr__(self, name, value):
        internal = {
            "field", "feature_provider", "feature_dim", "node_bank",
            "feature_extractor", "target_builder",
            "risk_pain_weight", "risk_uncertainty_weight",
            "risk_error_weight", "risk_value_weight",
            "risk_ensemble_uncertainty_weight",
            "value_uncertainty_bonus",
            "fast_head", "fast_scale", "fast_gamma",
            "fast_cap_abs", "fast_cap_frac", "fast_use_gate",
            "fast_gate_alpha", "fast_gate_deadzone",
            "fast_gate_warmup", "fast_gate_cap_scale",
            "fast_advantage", "fast_gate_value", "fast_steps",
            "fast_last_error", "fast_clipped", "fast_residuals",
            "fast_risk_head", "fast_risk_scale", "fast_risk_gamma",
            "fast_risk_cap_abs", "fast_risk_cap_frac",
            "fast_risk_use_gate", "fast_risk_gate_alpha",
            "fast_risk_gate_deadzone", "fast_risk_gate_warmup",
            "fast_risk_gate_min_positive", "fast_risk_residual_deadzone",
            "fast_risk_base_mse", "fast_risk_cand_mse",
            "fast_risk_positive_steps", "fast_risk_advantage",
            "fast_risk_gate_value",
            "fast_risk_evidence_steps", "fast_risk_control_review",
            "fast_risk_version", "fast_risk_approved_version",
            "fast_risk_trial_version", "fast_risk_intervened",
            "fast_risk_steps", "fast_risk_last_error",
            "fast_risk_clipped", "fast_risk_residuals",
            "value_head", "risk_head",
            "memory_readout", "memory_scale", "memory_allowed_spaces",
        }
        if name in internal or "field" not in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.field, name, value)

    def __getattr__(self, name):
        base = object.__getattribute__(self, "__dict__").get("field")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def __setstate__(self, state) -> None:
        # Checkpoints written before the fast head lived on the bank do not
        # carry its attributes; backfill them so old pickles stay usable.
        self.__dict__.update(state)
        defaults = {
            "feature_provider": None,
            "feature_dim": None,
            "node_bank": None,
            "feature_extractor": None,
            "target_builder": None,
            "risk_pain_weight": 1.0,
            "risk_uncertainty_weight": 0.05,
            "risk_error_weight": 0.0,
            "risk_value_weight": 0.0,
            "risk_ensemble_uncertainty_weight": 0.0,
            "value_uncertainty_bonus": 0.0,
            "fast_head": None,
            "fast_scale": 0.5,
            "fast_gamma": float(
                getattr(self.field, "value_gamma", 0.98)
            ),
            "fast_cap_abs": 1.0,
            "fast_cap_frac": 0.05,
            "fast_use_gate": False,
            "fast_gate_alpha": 0.02,
            "fast_gate_deadzone": 0.01,
            "fast_gate_warmup": 64,
            "fast_gate_cap_scale": 10.0,
            "fast_advantage": 0.0,
            "fast_gate_value": 0.0,
            "fast_steps": 0,
            "fast_last_error": 0.0,
            "fast_clipped": 0,
            "fast_residuals": 0,
            "fast_risk_head": None,
            "fast_risk_scale": 0.5,
            "fast_risk_gamma": float(
                getattr(self.field, "pain_gamma", 0.8)
            ),
            "fast_risk_cap_abs": 0.5,
            "fast_risk_cap_frac": 0.5,
            "fast_risk_use_gate": False,
            "fast_risk_gate_alpha": 0.02,
            "fast_risk_gate_deadzone": 0.05,
            "fast_risk_gate_warmup": 64,
            "fast_risk_gate_min_positive": 2,
            "fast_risk_residual_deadzone": 0.0,
            "fast_risk_base_mse": 0.0,
            "fast_risk_cand_mse": 0.0,
            "fast_risk_positive_steps": 0,
            "fast_risk_advantage": 0.0,
            "fast_risk_gate_value": 0.0,
            "fast_risk_evidence_steps": 0,
            "fast_risk_control_review": False,
            "fast_risk_version": 0,
            "fast_risk_approved_version": None,
            "fast_risk_trial_version": None,
            "fast_risk_intervened": False,
            "fast_risk_steps": 0,
            "fast_risk_last_error": 0.0,
            "fast_risk_clipped": 0,
            "fast_risk_residuals": 0,
            "memory_readout": None,
            "memory_scale": 1.0,
            "memory_allowed_spaces": None,
        }
        legacy_evidence = "fast_risk_version" not in state
        for name, value in defaults.items():
            if name not in self.__dict__:
                object.__setattr__(self, name, value)
        if legacy_evidence:
            self.clear_fast_risk_evidence()
        if "value_head" not in self.__dict__:
            object.__setattr__(self, "value_head", _FieldValueHead(self))
        if "risk_head" not in self.__dict__:
            object.__setattr__(self, "risk_head", _FieldRiskHead(self))


# Backward-compatible names; both now resolve to the one canonical bank.
FieldReadoutBank = ReadoutBank
FeatureReadoutBank = ReadoutBank
