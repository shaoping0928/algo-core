"""Factual and frozen node forecasts through the ordinary system loop."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (
    Node, NodeBank, PointMass, SystemConfig, build_reference_system, build_search_system,
)
from core.arch.node_reasoning import NodeReasoningConfig
from core.arch.types import Signal


class Echo:
    """Unobserved initial phase. All positions, including resets, are scored."""
    obs_dim = 2
    action_space = (0,)

    def __init__(self, seed):
        self.seed = seed

    def reset(self):
        self.now, self.older = (1. if self.seed & mask else -1. for mask in (1, 2))
        return np.array([self.now, 0.])

    def step(self, action):
        self.now, self.older = self.older, self.now
        return np.array([self.now, 0.]), Signal(), False


class NodeReasoningLoopTests(unittest.TestCase):
    def test_every_fitted_frame_scored_including_resets_with_frozen_fresh_prefixes(self):
        cfg = SystemConfig(max_episode_steps=8, horizon=1, node_reasoning=NodeReasoningConfig())
        bank = NodeBank([Node(41, "pair", "observed", 0, 2, True)])
        system = build_reference_system(Echo, cfg, node_bank=bank)
        tree, brain = system.experience_tree, system.node_reasoning
        self.assertEqual(tree.node_history.node_ids, (41, 41))
        first = system.collect_round(32)
        self.assertFalse(any("node_reasoning" in r.info for r in first))
        self.assertFalse(tree.node_history.addresses(41))
        self.assertEqual(brain.clock, 0)
        self.assertNotIn("node_reasoning", system.evaluate(1, details=True))
        system.fit(first)
        rows = system.collect_round(128)
        self.assertEqual(brain.clock, len(rows))
        self.assertTrue(all("node_reasoning" in r.info for r in rows))
        self.assertTrue(any(e["action"] == "active" for e in brain.events))
        # The deployed forecast stays in the factual tree even where the
        # shadow chooses to read a lag and issues a better prediction.
        self.assertTrue(any(
            tuple(f.prediction) != r.info["node_reasoning"]["prediction"]
            for f, r in zip(tree.frames[32:], rows, strict=True)))
        self.assertTrue(all(f.prediction == [0., 0.] for f in tree.frames[32:]))
        frozen = pickle.dumps(brain)
        system.encode_transitions(rows)
        with patch.object(brain, "issue", wraps=brain.issue) as issue:
            self.assertNotIn("node_reasoning", system.evaluate(1))
            issue.assert_not_called()
            result = system.evaluate(8, details=True)
            self.assertEqual(issue.call_count, 64)
            self.assertTrue(all(not c.kwargs["learn"] for c in issue.call_args_list))
        self.assertEqual(result["node_reasoning"], dict(
            predictions=64, changed=56, mse=.0625, baseline_mse=.5))
        self.assertEqual(len(tree.frames), 160)
        self.assertEqual(frozen, pickle.dumps(brain))

    def test_circuit_and_tree_already_visible_at_first_choice(self):
        cfg = SystemConfig(max_episode_steps=8, horizon=1, node_reasoning=NodeReasoningConfig(
            passive_inputs=True, association_spread=True, internal_sensing="adaptive",
            sequence_exploration=True))
        bank = NodeBank([Node(41, "pair", "observed", 0, 2, True)], circuit_field=True)
        system = build_reference_system(Echo, cfg, node_bank=bank)
        system.fit(system.collect_round(32))
        rows = system.collect_round(128)
        first = [trial["internal"][0] for row in rows
                 for trial in row.info["node_reasoning"]["trials"] if "internal" in trial]
        self.assertTrue(any(x.get("entry.0.slow") and "entry.0.passage" in x
                            and "entry.0.episode" in x for x in first))
        self.assertTrue(all(x["clock"] == 0 and "value" not in x for x in first))
        metrics = system.evaluate(8, details=True)["node_reasoning"]
        self.assertEqual(metrics["passive_frames"], 64)
        self.assertEqual(metrics["empty_reads"], 0)
        self.assertEqual(metrics["reads"], 56)
        self.assertEqual(metrics["mse"], .0625)

    def test_no_extra_circuit_time_or_action_changes(self):
        def run(reasoning):
            cfg = SystemConfig(max_episode_steps=8, horizon=1, experience_tree=True,
                               node_reasoning=reasoning)
            system = build_search_system(PointMass, cfg, node_circuit_gpu=False, n_trees=2)
            system.fit(system.collect_round(16))
            rows = system.collect_round(24)
            result = system.evaluate(2, details=True)
            return rows, list(system.experience_tree.frames), result

        reference, plain_frames, plain_results = run(None)
        trial, frames, results = run(NodeReasoningConfig(window=4))
        self.assertEqual(plain_frames, frames)
        self.assertNotIn("node_reasoning", plain_results)
        self.assertEqual(results.pop("node_reasoning")["predictions"], sum(results["world_steps"]))
        self.assertEqual(plain_results, results)
        for base, current in zip(reference, trial, strict=True):
            self.assertNotIn("node_reasoning", base.info)
            np.testing.assert_array_equal(base.info["next_circuit_values"],
                                          current.info["next_circuit_values"])
        for enabled in (False, True):
            sensed, sensed_frames, metrics = run(NodeReasoningConfig(
                window=4, internal_sensing="adaptive", sequence_exploration=True,
                passive_inputs=enabled, association_spread=enabled))
            self.assertEqual(sensed_frames, plain_frames)
            metrics.pop("node_reasoning")
            self.assertEqual(metrics, plain_results)
            for base, current in zip(reference, sensed, strict=True):
                np.testing.assert_array_equal(base.info["next_circuit_values"],
                                              current.info["next_circuit_values"])

    def test_failed_external_step_cancels_before_retry_without_a_node_bank(self):
        cfg = SystemConfig(max_episode_steps=8, horizon=1, node_reasoning=NodeReasoningConfig())
        system = build_reference_system(PointMass, cfg)
        system.fit(system.collect_round(16))
        brain = system.node_reasoning

        def failed(action):
            self.assertIsNotNone(brain.pending)
            raise RuntimeError("lost observation")

        with patch.object(PointMass, "step", side_effect=failed):
            with self.assertRaisesRegex(RuntimeError, "lost observation"):
                system.collect_round(1)
        self.assertIsNone(brain.pending)
        self.assertEqual(brain.clock, 0)
        self.assertEqual(len(system.experience_tree.frames), 16)
        self.assertIn("node_reasoning", system.collect_round(1)[0].info)
        self.assertEqual(brain.clock, 1)

    def test_uncommitted_position_cannot_earn_credit(self):
        cfg = SystemConfig(horizon=1, node_reasoning=NodeReasoningConfig())
        system = build_reference_system(PointMass, cfg)
        system.fit(system.collect_round(16))
        with patch.object(system.experience_tree, "append", return_value=False):
            row, = system.collect_round(1)
        self.assertNotIn("node_reasoning", row.info)
        self.assertIsNone(system.node_reasoning.pending)
        self.assertEqual(system.node_reasoning.clock, 0)
