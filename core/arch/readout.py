"""Readout interfaces for value/risk heads.

Phase A keeps the existing forest field as the implementation, but exposes it
through a small readout bank so planners and loops stop depending on the
concrete ``LocalForestValue`` class.  Phase B can then plug node/stage/
association features into the same heads without changing the decision layer.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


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

    def __getattr__(self, name):
        base = object.__getattribute__(self, "__dict__").get("field")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)
