"""Tests for the behavior-preserving readout facade."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.readout import FieldReadoutBank, RiskHead, ValueHead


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


if __name__ == "__main__":
    unittest.main()
