"""Unit tests for the per-step online value head and residual adapter."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.online_value import OnlineResidualValue, OnlineValueHead
from core.arch.types import Signal, State


class _FakeBase:
    value_gamma = 0.9

    def __init__(self):
        self.read_only = False
        self.fit_calls = 0

    def predict_batch(self, states):
        states = np.asarray(states, dtype=float)
        return np.zeros(len(states)), np.zeros(len(states))

    def predict_risk_actions(self, states):
        return np.zeros((len(states), 2))

    def fit(self, transitions):
        self.fit_calls += 1

    def extra(self):
        return "base"


class OnlineValueTests(unittest.TestCase):
    def test_head_update_moves_prediction_toward_target(self) -> None:
        head = OnlineValueHead(2, learning_rate=0.1)
        state = np.asarray([1.0, 0.0])
        before = float(head.predict(state[None])[0])
        head.update(state, 1.0)
        after = float(head.predict(state[None])[0])
        self.assertGreater(after, before)

    def test_adapter_adds_residual_and_delegates(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.1)
        adapter = OnlineResidualValue(base, head, scale=0.5)
        states = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        _, value = adapter.predict_batch(states)
        np.testing.assert_allclose(value, 0.0)
        head.update(states[0], 2.0)
        _, value = adapter.predict_batch(states)
        self.assertGreater(float(value[0]), 0.0)
        self.assertEqual(adapter.extra(), "base")
        adapter.fit([])
        self.assertEqual(base.fit_calls, 1)

    def test_read_only_is_forwarded(self) -> None:
        base = _FakeBase()
        adapter = OnlineResidualValue(base, OnlineValueHead(2))
        adapter.read_only = True
        self.assertTrue(base.read_only)
        self.assertTrue(adapter.read_only)

    def test_observe_transition_updates_head(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.1)
        adapter = OnlineResidualValue(base, head, scale=1.0)
        state = State(np.asarray([1.0, 0.0]))
        next_state = State(np.asarray([0.0, 1.0]))
        signal = Signal(dopamine=1.0, pain=0.0, done=True)
        error = adapter.observe_transition(state, next_state, signal)
        self.assertAlmostEqual(error, 1.0, places=6)
        self.assertEqual(adapter.steps, 1)
        self.assertGreater(float(np.linalg.norm(head.weights)), 0.0)

    def test_residual_trust_region_caps_large_head_output(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([10.0, 10.0])
        adapter = OnlineResidualValue(
            base, head, scale=1.0,
            residual_cap_abs=1.0,
            residual_cap_frac=0.05,
        )
        states = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        _, value = adapter.predict_batch(states)
        # Base value is zero, so the absolute floor is the active cap.
        np.testing.assert_allclose(value, [1.0, 1.0])
        self.assertEqual(adapter.clipped_values, 2)
        self.assertAlmostEqual(adapter.stats()["clip_rate"], 1.0)

    def test_residual_trust_region_uses_fraction_of_base_value(self) -> None:
        class _HundredBase(_FakeBase):
            def predict_batch(self, states):
                states = np.asarray(states, dtype=float)
                return np.zeros(len(states)), np.full(len(states), 100.0)

        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([100.0, 0.0])
        adapter = OnlineResidualValue(
            _HundredBase(), head, scale=1.0,
            residual_cap_abs=1.0,
            residual_cap_frac=0.05,
        )
        _, value = adapter.predict_batch(np.asarray([[1.0, 0.0]]))
        # 5% of 100 is 5, above the absolute floor.
        self.assertAlmostEqual(float(value[0]), 105.0, places=6)

    def test_reset_head_clears_episode_local_weights(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.1)
        adapter = OnlineResidualValue(base, head, scale=1.0)
        state = State(np.asarray([1.0, 0.0]))
        signal = Signal(dopamine=1.0, pain=0.0, done=True)
        adapter.observe_transition(state, state, signal)
        self.assertGreater(float(np.linalg.norm(head.weights)), 0.0)
        adapter.reset_head()
        self.assertEqual(float(np.linalg.norm(head.weights)), 0.0)
        self.assertEqual(head.bias, 0.0)
        self.assertEqual(adapter.steps, 0)

    def test_reliability_gate_opens_when_online_reduces_error(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.5)
        adapter = OnlineResidualValue(
            base, head, scale=1.0,
            residual_cap_abs=1.0,
            residual_cap_frac=0.05,
            gate=True,
            gate_alpha=1.0,
            gate_deadzone=0.0,
            gate_warmup=0,
            gate_cap_scale=10.0,
        )
        state = State(np.asarray([1.0, 0.0]))
        signal = Signal(dopamine=1.0, pain=0.0, done=True)
        for _ in range(5):
            adapter.observe_transition(state, state, signal)
        self.assertGreater(adapter.gate_value, 0.0)
        _, value = adapter.predict_batch(np.asarray([[1.0, 0.0]]))
        self.assertGreater(float(value[0]), 0.0)

    def test_reliability_gate_stays_closed_without_advantage(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.5)
        adapter = OnlineResidualValue(
            base, head, scale=1.0,
            gate=True,
            gate_alpha=1.0,
            gate_deadzone=0.01,
            gate_warmup=0,
        )
        state = State(np.asarray([1.0, 0.0]))
        signal = Signal(dopamine=0.0, pain=0.0, done=True)
        for _ in range(5):
            adapter.observe_transition(state, state, signal)
        self.assertLessEqual(adapter.gate_value, 0.01)

    def test_state_transform_feeds_feature_space_head(self) -> None:
        base = _FakeBase()
        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([1.0, 0.0])
        adapter = OnlineResidualValue(
            base, head, scale=1.0,
            residual_cap_abs=10.0,
            state_transform=lambda states: np.asarray(states) * 2.0,
        )
        _, value = adapter.predict_batch(np.asarray([[1.0, 0.0]]))
        self.assertAlmostEqual(float(value[0]), 2.0, places=6)

    def test_head_dimension_mismatch_raises(self) -> None:
        head = OnlineValueHead(2)
        with self.assertRaises(ValueError):
            head.update(np.asarray([1.0]), 1.0)


if __name__ == "__main__":
    unittest.main()
