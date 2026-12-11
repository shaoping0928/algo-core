"""Canonical value/risk readout bank.

The planner and loop consume one readout object, not the concrete forest field.
``LocalForestValue`` remains an implementation detail behind the bank.  A shared
feature provider (state/node/region/edge) can be plugged in without changing the
decision layer; value and risk are sibling heads over the same features.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .types import State, StateTransition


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

    def __init__(self, field, feature_provider=None) -> None:
        self.field = field
        self.feature_provider = feature_provider
        self.feature_dim = (
            int(feature_provider.dim)
            if feature_provider is not None else None
        )
        self.value_head = _FieldValueHead(self)
        self.risk_head = _FieldRiskHead(self)

    def _states(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        provider = self.feature_provider
        if provider is None:
            return states
        transform_batch = getattr(provider, "transform_batch", None)
        if callable(transform_batch):
            out = np.asarray(transform_batch(states), dtype=float)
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

    def predict_batch(self, states: np.ndarray):
        return self.field.predict_batch(self._states(states))

    def predict_risk_actions(self, states: np.ndarray):
        return self.field.predict_risk_actions(self._states(states))

    def fit(self, transitions):
        rows = list(transitions)
        if self.feature_provider is not None:
            self.feature_provider.fit(rows)
        return self.field.fit(self._transitions(rows))

    @property
    def read_only(self) -> bool:
        return bool(getattr(self.field, "read_only", False))

    @read_only.setter
    def read_only(self, value: bool) -> None:
        self.field.read_only = bool(value)

    def __setattr__(self, name, value):
        internal = {
            "field", "feature_provider", "feature_dim",
            "value_head", "risk_head",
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


# Backward-compatible names; both now resolve to the one canonical bank.
FieldReadoutBank = ReadoutBank
FeatureReadoutBank = ReadoutBank
