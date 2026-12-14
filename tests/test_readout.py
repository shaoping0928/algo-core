"""Tests for the behavior-preserving readout facade."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.memory_nodes import (
    MemoryContext,
    MemoryGraph,
    MemoryKeys,
    MemoryStats,
)
from core.arch.memory_readout import MemoryReadout
from core.arch.online_value import OnlineResidualValue, OnlineValueHead
from core.arch.readout import (
    FeatureReadoutBank,
    FieldReadoutBank,
    ReadoutBank,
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

    def test_memory_readout_residual_is_opt_in(self) -> None:
        bank = ReadoutBank(_FakeField())
        states = np.asarray([[0.1, 1.0]])
        states_before = states.copy()
        baseline = bank.input_batch(states)
        graph = MemoryGraph()
        graph.add(
            "frame", [1.0, 0.0], {"net": 0.5, "pain": 0.1},
            stats=MemoryStats(count=2, support=2.0),
        )
        bank.enable_memory_readout(
            MemoryReadout(graph, space="hidden", k=1),
        )
        with_memory = bank.input_batch(
            states, memory_keys=[[1.0, 0.0]],
        )
        gate = 2.0 / 3.0
        self.assertAlmostEqual(
            float(with_memory["value"][0]),
            float(baseline["value"][0]) + gate * 0.5,
        )
        self.assertAlmostEqual(
            float(with_memory["pain"][0]),
            float(baseline["pain"][0]) + gate * 0.1,
        )
        self.assertAlmostEqual(
            float(with_memory["risk"][0]),
            float(with_memory["pain"][0]),
        )
        np.testing.assert_allclose(
            bank.input_batch(states)["value"], baseline["value"],
        )
        risk, value = bank.decision_batch(
            states, memory_keys=[[1.0, 0.0]],
        )
        np.testing.assert_allclose(value, with_memory["value"])
        np.testing.assert_allclose(risk, with_memory["risk"])
        np.testing.assert_allclose(states, states_before)

    def test_memory_readout_space_policy(self) -> None:
        graph = MemoryGraph()
        graph.add(
            "preference",
            keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
            value={"net": 1.0},
        )
        focus = MemoryReadout(graph, space="focus")
        bank = ReadoutBank(_FakeField())
        bank.enable_memory_readout(focus, allowed_spaces=("focus",))
        self.assertIs(bank.memory_readout, focus)
        self.assertEqual(bank.memory_allowed_spaces, ("focus",))

        content = MemoryReadout(graph, space="hidden")
        with self.assertRaises(ValueError):
            bank.enable_memory_readout(
                content, allowed_spaces=("focus",),
            )

    def test_memory_keys_must_be_vectors(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [1.0, 0.0], {"net": 1.0})
        bank = ReadoutBank(_FakeField())
        bank.enable_memory_readout(
            MemoryReadout(graph, space="hidden", k=1),
        )
        with self.assertRaises(ValueError):
            bank.input_batch(
                np.asarray([[0.0, 0.0]]), memory_keys=[1.0],
            )

    def test_memory_readout_honours_before(self) -> None:
        bank = ReadoutBank(_FakeField())
        graph = MemoryGraph()
        graph.add(
            "frame", [1.0, 0.0], {"net": 1.0},
            context=MemoryContext(episode=0, step=5),
        )
        graph.add(
            "frame", [1.0, 0.0], {"net": 9.0},
            context=MemoryContext(episode=1, step=0),
        )
        bank.enable_memory_readout(
            MemoryReadout(graph, space="hidden", k=1),
        )
        result = bank.input_batch(
            np.asarray([[0.0, 0.0]]), memory_keys=[[1.0, 0.0]],
            memory_before=(0, 6),
        )
        self.assertAlmostEqual(float(result["value"][0]), 0.5)
        with self.assertRaises(ValueError):
            bank.input_batch(
                np.asarray([[0.0, 0.0]]), memory_keys=[],
            )


class FastReadoutTests(unittest.TestCase):
    def _bank(self, cap_abs: float = 10.0):
        field = _FakeField()
        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([1.0, 1.0])
        bank = ReadoutBank(field)
        bank.enable_fast(
            head, scale=1.0,
            residual_cap_abs=cap_abs,
            residual_cap_frac=0.05,
        )
        return bank, head

    def test_fast_head_adds_residual_to_value_only(self) -> None:
        bank, _ = self._bank()
        states = np.asarray([[1.0, 2.0]])
        risk, value = bank.predict_batch(states)
        # Base risk/value are (2, 6); the fast head only shifts value.
        np.testing.assert_allclose(risk, [2.0])
        np.testing.assert_allclose(value, [9.0])
        np.testing.assert_allclose(
            bank.value_head.predict(states), value,
        )
        np.testing.assert_allclose(
            bank.risk_head.predict(states), risk,
        )

    def test_fast_residual_is_capped_and_counted(self) -> None:
        bank, _ = self._bank(cap_abs=1.0)
        head = bank.fast_head
        head.weights[:] = np.asarray([10.0, 10.0])
        _, value = bank.predict_batch(np.asarray([[1.0, 2.0]]))
        # Base value 6, absolute cap 1 applies.
        np.testing.assert_allclose(value, [7.0])
        self.assertEqual(bank.stats()["clip_rate"], 1.0)

    def test_fast_head_uses_shared_feature_provider(self) -> None:
        bank = ReadoutBank(_EchoField(), _DoubleFeatureProvider())
        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([1.0, 0.0])
        bank.enable_fast(head, scale=1.0, residual_cap_abs=10.0)
        _, value = bank.predict_batch(np.asarray([[1.0, 2.0]]))
        # Features (2, 4) -> field value 4 + head output 2.
        np.testing.assert_allclose(value, [6.0])

    def test_observe_transition_updates_and_resets_head(self) -> None:
        bank, head = self._bank()
        state = State(np.asarray([0.0, 1.0]))
        signal = Signal(dopamine=1.0, pain=0.0, done=True)
        error = bank.observe_transition(state, state, signal)
        self.assertLess(error, 0.0)
        self.assertGreater(bank.stats()["weight_norm"], 0.0)
        self.assertEqual(bank.stats()["steps"], 1)
        bank.reset_head()
        self.assertEqual(bank.stats()["steps"], 0)
        self.assertEqual(float(np.linalg.norm(head.weights)), 0.0)

    def test_bank_matches_legacy_adapter(self) -> None:
        states = np.asarray([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
        signal = Signal(dopamine=1.0, pain=0.0, done=False)

        legacy_base = _FakeField()
        legacy_head = OnlineValueHead(2, learning_rate=0.1)
        legacy = OnlineResidualValue(
            legacy_base, legacy_head, scale=0.5,
            residual_cap_abs=2.0, residual_cap_frac=0.05,
        )

        bank, bank_head = self._bank()
        bank_head.weights.fill(0.0)
        bank_head.bias = 0.0
        bank_head.learning_rate = 0.1
        bank.fast_scale = 0.5
        bank.fast_cap_abs = 2.0
        bank.fast_cap_frac = 0.05

        for row in states:
            state = State(row)
            legacy_error = legacy.observe_transition(state, state, signal)
            bank_error = bank.observe_transition(state, state, signal)
            self.assertAlmostEqual(legacy_error, bank_error, places=9)

        _, legacy_value = legacy.predict_batch(states)
        _, bank_value = bank.predict_batch(states)
        np.testing.assert_allclose(bank_value, legacy_value, rtol=1e-9)
        self.assertEqual(
            bank.stats()["clip_rate"], legacy.stats()["clip_rate"],
        )

    def test_old_pickle_state_backfills_fast_defaults(self) -> None:
        bank = ReadoutBank(_FakeField())
        state = dict(bank.__dict__)
        for name in [key for key in state if key.startswith("fast_")]:
            del state[name]
        legacy = ReadoutBank.__new__(ReadoutBank)
        legacy.__setstate__(state)
        risk, value = legacy.predict_batch(np.asarray([[1.0, 2.0]]))
        np.testing.assert_allclose(risk, [2.0])
        np.testing.assert_allclose(value, [6.0])
        self.assertIsNone(legacy.fast_head)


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

    def test_fast_risk_head_and_ensemble_uncertainty(self) -> None:
        class _EnsembleField(_EchoField):
            pain_gamma = 0.8

            def predict_ensemble_std(self, states):
                return np.full(len(states), 0.4, dtype=float)

        bank = ReadoutBank(
            _EnsembleField(), risk_ensemble_uncertainty_weight=0.5,
        )
        risk_head = OnlineValueHead(2, learning_rate=0.5, clip=2.0)
        bank.enable_fast_risk(
            risk_head, scale=1.0, residual_cap_abs=0.5, residual_cap_frac=0.5,
        )
        state = State(np.asarray([0.1, 1.0]))
        err = bank.observe_transition(
            state, state, Signal(dopamine=0.0, pain=1.0, done=True),
        )
        self.assertGreater(err, 0.0)
        stats = bank.stats()
        self.assertTrue(stats["fast_risk"])
        self.assertEqual(stats["fast_risk_steps"], 1)
        pain_after, _ = bank.predict_batch(np.asarray([[0.1, 1.0]]))
        self.assertGreater(float(pain_after[0]), 0.1)

        inputs = bank.input_batch(np.asarray([[0.1, 1.0]]))
        self.assertAlmostEqual(
            float(inputs["risk"][0]),
            float(inputs["pain"][0]) + 0.5 * 0.4,
        )
        bank.reset_head()
        self.assertEqual(bank.stats()["fast_risk_steps"], 0)

    def test_value_uncertainty_bonus_training_only(self) -> None:
        class _ValueUncField(_EchoField):
            def predict_value_ensemble_std(self, states):
                return np.full(len(states), 0.75, dtype=float)

        bank = ReadoutBank(_ValueUncField(), value_uncertainty_bonus=2.0)
        probe = np.asarray([[0.2, 3.0]])
        bank.read_only = False
        _, train_val = bank.decision_batch(probe)
        self.assertAlmostEqual(float(train_val[0]), 3.0 + 2.0 * 0.75)

        bank.read_only = True
        _, eval_val = bank.decision_batch(probe)
        self.assertAlmostEqual(float(eval_val[0]), 3.0)


if __name__ == "__main__":
    unittest.main()
