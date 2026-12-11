"""Tests for the behavior-preserving readout facade."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.readout import (
    FeatureReadoutBank,
    FieldReadoutBank,
    RiskHead,
    ValueHead,
)
from core.arch.types import Signal, State, StateTransition


class _FakeField:
    read_only = False

    def __init__(self):
        self.fit_calls = 0

    def predict_batch(self, states):
        states = np.asarray(states, dtype=float)
        return states[:, 0] * 2.0, states[:, 1] * 3.0

    def predict_risk_actions(self, states):
        states = np.asarray(states, dtype=float)
        return np.stack([states[:, 0], states[:, 1]], axis=1)

    def fit(self, transitions):
        self.fit_calls += 1

    def extra(self):
        return "field"


class ReadoutTests(unittest.TestCase):
    def test_bank_matches_field_outputs(self) -> None:
        field = _FakeField()
        bank = FieldReadoutBank(field)
        states = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        risk, value = bank.predict_batch(states)
        np.testing.assert_allclose(risk, [2.0, 6.0])
        np.testing.assert_allclose(value, [6.0, 12.0])
        np.testing.assert_allclose(
            bank.risk_head.predict(states), risk,
        )
        np.testing.assert_allclose(
            bank.value_head.predict(states), value,
        )
        np.testing.assert_allclose(
            bank.risk_head.predict_actions(states),
            field.predict_risk_actions(states),
        )

    def test_bank_delegates_fit_and_attributes(self) -> None:
        field = _FakeField()
        bank = FieldReadoutBank(field)
        bank.fit([])
        self.assertEqual(field.fit_calls, 1)
        self.assertEqual(bank.extra(), "field")

    def test_read_only_is_forwarded(self) -> None:
        field = _FakeField()
        bank = FieldReadoutBank(field)
        bank.read_only = True
        self.assertTrue(field.read_only)
        self.assertTrue(bank.read_only)

    def test_heads_satisfy_protocols(self) -> None:
        bank = FieldReadoutBank(_FakeField())
        self.assertIsInstance(bank.value_head, ValueHead)
        self.assertIsInstance(bank.risk_head, RiskHead)


class _EchoField:
    read_only = False

    def __init__(self):
        self.fit_calls = 0
        self.last_fit_states = []

    def predict_batch(self, states):
        states = np.asarray(states, dtype=float)
        return states[:, 0], states[:, 1]

    def predict_risk_actions(self, states):
        states = np.asarray(states, dtype=float)
        return np.stack([states[:, 0], states[:, 1]], axis=1)

    def fit(self, transitions):
        self.fit_calls += 1
        self.last_fit_states = [
            row.state.as_array().copy() for row in transitions
        ]


class _DoubleFeatureProvider:
    dim = 2

    def __init__(self):
        self.fit_calls = 0

    def transform(self, state):
        return np.asarray(state.as_array(), dtype=float) * 2.0

    def fit(self, transitions):
        self.fit_calls += 1


class FeatureReadoutTests(unittest.TestCase):
    def test_feature_bank_transforms_predictions(self) -> None:
        field = _EchoField()
        provider = _DoubleFeatureProvider()
        bank = FeatureReadoutBank(field, provider)
        risk, value = bank.predict_batch(np.asarray([[1.0, 2.0]]))
        np.testing.assert_allclose(risk, [2.0])
        np.testing.assert_allclose(value, [4.0])
        self.assertEqual(bank.feature_dim, 2)

    def test_feature_bank_transforms_fit_transitions(self) -> None:
        field = _EchoField()
        provider = _DoubleFeatureProvider()
        bank = FeatureReadoutBank(field, provider)
        state = State(np.asarray([1.0, 2.0]))
        row = StateTransition(
            state=state,
            action=0,
            next_state=state,
            signal=Signal(dopamine=1.0, pain=0.0, done=True),
        )
        bank.fit([row])
        self.assertEqual(provider.fit_calls, 1)
        self.assertEqual(field.fit_calls, 1)
        np.testing.assert_allclose(field.last_fit_states[0], [2.0, 4.0])


if __name__ == "__main__":
    unittest.main()
