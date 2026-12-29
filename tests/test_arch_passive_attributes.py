import pickle
import unittest

import numpy as np

from core.arch import (
    Node,
    NodeAttributeGraph,
    NodeBank,
    PassiveAttributeConfig,
    PassiveAttributeField,
    State,
    SystemConfig,
    build_search_system,
)
from tests.test_stage_recall import Stream


def _persistence_predictor(state, action, history):
    return state


class PassiveAttributeTests(unittest.TestCase):
    def test_config_validation(self):
        for kw in (
            dict(memory_capacity=0),
            dict(feedback_capacity=0),
            dict(cooccurrence_rate=0.0),
            dict(error_rate=1.5),
            dict(error_rate=float("nan")),
            dict(prior_error=-1.0),
            dict(similarity_floor=1.1),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                PassiveAttributeConfig(**kw)

    def _bank(self):
        return NodeBank([
            Node(0, "x", "observed", 0, 1, True),
            Node(1, "y", "observed", 1, 2, True),
        ])

    def test_layers_are_separate_from_core_state_and_feedback_settles(self):
        bank = self._bank()
        field = PassiveAttributeField(
            bank, PassiveAttributeConfig(memory_capacity=4, feedback_capacity=4),
        )
        state = bank.annotate(State([0.0, 1.0]))
        before = state.as_array().copy()
        prediction = bank.annotate(State([1.0, 0.0]))
        report = field.issue(
            state, episode=3, step=0, action=1, prediction=prediction,
        )
        self.assertEqual(report["nodes"], 2)
        np.testing.assert_array_equal(state.as_array(), before)
        for node_id in (0, 1):
            attrs = field.node_attributes(node_id)
            for kind in (
                "cooccur", "association", "memory", "memory_match",
                "prediction", "confidence",
            ):
                self.assertIn(kind, attrs)
            self.assertTrue(attrs["prediction"].pending)
            self.assertEqual(attrs["memory_match"].value, 0.0)
        self.assertIsInstance(field.graph, NodeAttributeGraph)
        self.assertEqual(set(field.graph.layers) >= {
            "cooccur", "association", "memory", "prediction",
        }, True)

        outcome = bank.annotate(State([1.0, 0.0]))
        settled = field.settle(outcome)
        self.assertEqual(field.stats, {"issues": 1, "settled": 1, "comparisons": 2})
        self.assertEqual(len(field.feedback), 1)
        self.assertAlmostEqual(settled["persistence_mae"], 1.0)
        self.assertAlmostEqual(settled["prediction_mae"], 0.0)
        for node_id in (0, 1):
            attrs = field.node_attributes(node_id)
            self.assertFalse(attrs["prediction"].pending)
            self.assertIn("prediction_error", attrs)
            self.assertIn("memory_error", attrs)
            self.assertGreaterEqual(attrs["confidence"].value, 0.0)
            self.assertLessEqual(attrs["confidence"].value, 1.0)
        self.assertEqual(len(field._memory), 1)
        self.assertFalse(field.pending)

    def test_memory_recall_and_frequent_comparison_improve_over_persistence(self):
        bank = self._bank()
        field = PassiveAttributeField(
            bank,
            PassiveAttributeConfig(
                memory_capacity=8, error_rate=0.5, cooccurrence_rate=0.5,
            ),
            predictor=_persistence_predictor,
        )
        sequence = [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0],
                    [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        for step in range(len(sequence) - 1):
            state = bank.annotate(State(sequence[step]))
            field.issue(state, episode=0, step=step)
            field.settle(bank.annotate(State(sequence[step + 1])))
        self.assertGreater(len(field.feedback), 0)
        # Predictions come from the injected predictor (here persistence);
        # nearest-memory recall separately beats persistence on this stream.
        tail = list(field.feedback)[-2:]
        self.assertTrue(any(item["memory_mae"] < item["persistence_mae"] for item in tail))
        self.assertTrue(any(item["memory_match"] > 0.9 for item in tail))
        self.assertAlmostEqual(tail[-1]["prediction_mae"], tail[-1]["persistence_mae"])
        self.assertGreater(
            field.node_attributes(0)["cooccur"].value, 0.0,
        )
        self.assertGreater(
            abs(field.node_attributes(0)["association"].value), 0.0,
        )
        self.assertEqual(len(field._memory), len(sequence) - 1)

    def test_temporal_guard_invalid_inputs_cancel_and_reset(self):
        bank = self._bank()
        state = bank.annotate(State([0.0, 1.0]))
        without_predictor = PassiveAttributeField(
            bank, PassiveAttributeConfig(memory_capacity=2),
        )
        with self.assertRaises(ValueError):
            without_predictor.issue(state)
        field = PassiveAttributeField(
            bank, PassiveAttributeConfig(memory_capacity=2),
            predictor=_persistence_predictor,
        )
        field.issue(state)
        with self.assertRaises(RuntimeError):
            field.issue(state)
        field.cancel()
        self.assertFalse(field.pending)
        self.assertIsNone(field.settle(state))
        with self.assertRaises(ValueError):
            field.issue(bank.annotate(State([np.nan, 1.0])))
        with self.assertRaises(ValueError):
            field.issue(State([0.0]))
        for step in range(4):
            field.issue(bank.annotate(State([float(step % 2), 1.0 - step % 2])))
            field.settle(bank.annotate(State([float((step + 1) % 2), 1.0 - (step + 1) % 2])))
        self.assertEqual(len(field._memory), 2)
        restored = pickle.loads(pickle.dumps(field))
        self.assertEqual(restored.stats, field.stats)
        self.assertEqual(restored.graph.snapshot().keys(), field.graph.snapshot().keys())
        field.reset()
        self.assertEqual(field.stats, {"issues": 0, "settled": 0, "comparisons": 0})
        self.assertFalse(field.graph.layers)
        self.assertEqual(len(field.feedback), 0)

    def test_system_integration_is_opt_in_and_resets_with_run_state(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4, horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            passive_attributes=PassiveAttributeConfig(
                memory_capacity=3, feedback_capacity=3,
            ),
        )
        self.assertIsInstance(system.passive_attributes, PassiveAttributeField)
        rows = system.collect_round(12)
        self.assertEqual(system.passive_attributes.stats["settled"], len(rows))
        self.assertLessEqual(len(system.passive_attributes.feedback), 3)
        self.assertEqual(len(system.passive_attributes._memory), 3)
        self.assertTrue(all("passive_attributes" in row.info for row in rows))
        node_id = int(system.node_bank.nodes[0].id)
        attrs = system.passive_attributes.node_attributes(node_id)
        self.assertIn("prediction_error", attrs)
        self.assertIn("prediction", attrs)
        self.assertIn("cooccur", attrs)
        self.assertEqual(
            attrs["prediction"].value.shape,
            (int(system.node_bank.nodes[0].dim),),
        )
        system.reset_run_state()
        self.assertEqual(
            system.passive_attributes.stats,
            {"issues": 0, "settled": 0, "comparisons": 0},
        )
        self.assertFalse(system.passive_attributes.graph.layers)

        default = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        )
        self.assertIsNone(default.passive_attributes)

        with self.assertRaises(TypeError):
            build_search_system(Stream, passive_attributes=object())


if __name__ == "__main__":
    unittest.main()
