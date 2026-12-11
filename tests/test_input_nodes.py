"""Built-in input nodes (pain/value/risk) on the node bank."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import (
    InputNode,
    Node,
    NodeBank,
    PointMass,
    Signal,
    SlotNodeBank,
    State,
    SystemConfig,
    build_search_system,
)
from core.arch.online_value import OnlineValueHead
from core.arch.readout import ReadoutBank
from core.arch.sequence_planner import _eval_batch_intensities


class _Field:
    read_only = False
    value_gamma = 0.9

    def __init__(self, pain: float = 0.2, value: float = 0.0):
        self.pain = float(pain)
        self.value = float(value)
        self.fit_calls = 0

    def predict_batch(self, states):
        states = np.asarray(states, dtype=float)
        n = len(states)
        return np.full(n, self.pain), np.full(n, self.value)

    def predict_risk_actions(self, states):
        n = len(np.asarray(states, dtype=float))
        return np.zeros((n, 2))

    def fit(self, transitions):
        self.fit_calls += 1


def _bank() -> NodeBank:
    return NodeBank([Node(
        id=0, name="x", kind="observed",
        start=0, stop=1, observed=True,
    )])


class InputNodeTests(unittest.TestCase):
    def test_default_input_nodes_are_built_in(self) -> None:
        bank = _bank()
        self.assertEqual(bank.dim, 1)
        self.assertEqual(
            [(node.id, node.name, node.source) for node in bank.input_nodes],
            [(-1, "pain", "world"), (-2, "value", "internal"),
             (-3, "risk", "internal")],
        )
        self.assertEqual(
            bank.input_node_for("pain").id, -1,
        )
        summary = bank.summary()["input_nodes"]
        self.assertEqual(summary[0]["name"], "pain")
        self.assertEqual(summary[0]["source"], "world")

    def test_annotate_inputs_updates_state_values(self) -> None:
        bank = _bank()
        state = bank.annotate(State(np.asarray([1.0])))
        annotated = bank.annotate_inputs(state, {
            "pain": 1.0, "value": 0.5, "risk": 0.75,
        })
        self.assertEqual(bank.input_values(annotated), {
            "pain": 1.0, "value": 0.5, "risk": 0.75,
        })
        self.assertEqual(annotated.node_values, {
            -1: 1.0, -2: 0.5, -3: 0.75,
        })
        # The source state is unchanged.
        self.assertEqual(state.node_values, {})
        # Re-annotation preserves existing input values.
        same = bank.annotate(annotated)
        self.assertEqual(bank.input_values(same), bank.input_values(annotated))

    def test_slot_bank_exposes_input_nodes(self) -> None:
        bank = SlotNodeBank(max_nodes=2, slot_dim=1, active=1)
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        annotated = bank.annotate_inputs(state, {"risk": 0.4})
        self.assertEqual(bank.input_values(annotated), {"risk": 0.4})
        self.assertEqual(
            [node.name for node in bank.input_nodes],
            ["pain", "value", "risk"],
        )

    def test_custom_input_node_source_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            InputNode(id=-9, name="x", source="unknown")
        with self.assertRaises(ValueError):
            InputNode(id=9, name="x")

    def test_old_state_pickle_backfills_node_values(self) -> None:
        state = State(np.asarray([1.0]))
        old = dict(state.__dict__)
        del old["node_values"]
        restored = State.__new__(State)
        restored.__setstate__(old)
        self.assertEqual(restored.node_values, {})
        self.assertEqual(restored.as_array().tolist(), [1.0])


class ReadoutInputTests(unittest.TestCase):
    def test_annotate_state_uses_world_pain_and_risk_inputs(self) -> None:
        bank = _bank()
        readout = ReadoutBank(_Field(pain=0.2, value=1.5), node_bank=bank)
        state = bank.annotate(State(np.asarray([1.0])))
        annotated = readout.annotate_state(
            state, signal=Signal(pain=1.0, done=True),
        )
        values = bank.input_values(annotated)
        self.assertAlmostEqual(values["pain"], 1.0)
        self.assertAlmostEqual(values["value"], 1.5)
        self.assertGreaterEqual(values["risk"], values["pain"])
        self.assertEqual(
            readout.input_values(annotated), values,
        )
        # Without a world signal the pain input is zero, but risk still uses
        # the predicted pain field.
        initial = readout.annotate_state(state)
        initial_values = bank.input_values(initial)
        self.assertAlmostEqual(initial_values["pain"], 0.0)
        self.assertGreaterEqual(initial_values["risk"], 0.2)

    def test_risk_input_includes_fast_head_uncertainty(self) -> None:
        bank = _bank()
        readout = ReadoutBank(
            _Field(pain=0.1, value=-2.0), node_bank=bank,
            risk_uncertainty_weight=0.2,
            risk_value_weight=0.1,
        )
        head = OnlineValueHead(1, learning_rate=0.0)
        readout.enable_fast(head, scale=1.0)
        inputs = readout.input_batch(np.zeros((1, 1)))
        # pain 0.1 + uncertainty 0.2 + negative-value term 0.2
        self.assertAlmostEqual(float(inputs["pain"][0]), 0.1)
        self.assertAlmostEqual(float(inputs["risk"][0]), 0.5)
        risk, value = readout.decision_batch(np.zeros((1, 1)))
        self.assertAlmostEqual(float(risk[0]), 0.5)
        self.assertAlmostEqual(float(value[0]), -2.0)

    def test_planner_consumes_decision_batch(self) -> None:
        class Value:
            def decision_batch(self, states):
                n = len(np.asarray(states))
                return np.full(n, 7.0), np.full(n, 3.0)

        states = np.zeros((2, 1))
        risk, value = _eval_batch_intensities(
            Value(), states, State(np.zeros(1)),
        )
        np.testing.assert_allclose(risk, [7.0, 7.0])
        np.testing.assert_allclose(value, [3.0, 3.0])

    def test_system_state_carries_input_nodes(self) -> None:
        config = SystemConfig(
            rounds=1, steps_per_round=2, max_episode_steps=2,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
        )
        env = system.env_factory(0)
        obs = np.asarray(env.reset(), dtype=float)
        state = system.state(
            obs, np.zeros(0), signal=Signal(pain=1.0, done=True),
        )
        values = system.node_bank.input_values(state)
        self.assertEqual(set(values), {"pain", "value", "risk"})
        self.assertAlmostEqual(values["pain"], 1.0)
        self.assertGreaterEqual(values["risk"], 1.0)
        plan = system.policy.planner.plan(
            state, system.world, system.value, system.objective,
            (0, 1), np.zeros(0),
        )
        self.assertAlmostEqual(plan.components["input_pain"], 1.0)
        self.assertAlmostEqual(
            plan.components["input_risk"], values["risk"],
        )


if __name__ == "__main__":
    unittest.main()
