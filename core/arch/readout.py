"""Readout interfaces for value/risk heads.

Phase A keeps the existing forest field as the implementation, but exposes it
through a small readout bank so planners and loops stop depending on the
concrete ``LocalForestValue`` class.  Phase B can then plug node/stage/
association features into the same heads without changing the decision layer.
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
    def __init__(self, field) -> None:
        self.field = field

    def predict(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(self.field.predict_batch(states)[1], dtype=float)


class _FieldRiskHead:
    def __init__(self, field) -> None:
        self.field = field

    def predict(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(self.field.predict_batch(states)[0], dtype=float)

    def predict_actions(self, states: np.ndarray) -> np.ndarray:
        return self.field.predict_risk_actions(states)


class FieldReadoutBank:
    """Behavior-preserving readout facade over the existing forest field."""

    def __init__(self, field) -> None:
        self.field = field
        self.value_head = _FieldValueHead(field)
        self.risk_head = _FieldRiskHead(field)

    def predict_batch(self, states: np.ndarray):
        return self.field.predict_batch(states)

    def predict_risk_actions(self, states: np.ndarray):
        return self.field.predict_risk_actions(states)

    def fit(self, transitions):
        return self.field.fit(transitions)

    @property
    def read_only(self) -> bool:
        return bool(getattr(self.field, "read_only", False))

    @read_only.setter
    def read_only(self, value: bool) -> None:
        self.field.read_only = bool(value)

    def __setattr__(self, name, value):
        internal = {"field", "value_head", "risk_head"}
        if name in internal or "field" not in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.field, name, value)

    def __getattr__(self, name):
        base = object.__getattribute__(self, "__dict__").get("field")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


class FeatureReadoutBank:
    """Readout facade over a shared state/node/region/edge feature provider.

    The provider transforms each ``State`` into the shared feature vector; the
    underlying forest field is then trained and queried in that space.  This is
    the Phase B hook for node/stage/association features.
    """

    def __init__(self, field, feature_provider) -> None:
        self.field = field
        self.feature_provider = feature_provider
        self.feature_dim = int(feature_provider.dim)
        self.value_head = _FieldValueHead(self)
        self.risk_head = _FieldRiskHead(self)

    def _states(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        transform_batch = getattr(
            self.feature_provider, "transform_batch", None,
        )
        if callable(transform_batch):
            out = np.asarray(transform_batch(states), dtype=float)
            if out.ndim == 1:
                out = out[None, :]
            return out
        rows = [
            np.asarray(
                self.feature_provider.transform(State(row)),
                dtype=float,
            ).reshape(-1)
            for row in states
        ]
        return np.stack(rows) if rows else np.zeros((0, self.feature_dim))

    def _transitions(self, transitions):
        rows = []
        for row in transitions:
            state = row.state
            next_state = row.next_state
            state_vec = np.asarray(
                self.feature_provider.transform(state), dtype=float,
            ).reshape(-1)
            next_vec = np.asarray(
                self.feature_provider.transform(next_state), dtype=float,
            ).reshape(-1)
            rows.append(StateTransition(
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
        return rows

    def predict_batch(self, states: np.ndarray):
        return self.field.predict_batch(self._states(states))

    def predict_risk_actions(self, states: np.ndarray):
        return self.field.predict_risk_actions(self._states(states))

    def fit(self, transitions):
        rows = list(transitions)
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
