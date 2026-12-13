"""Exercise selective refitting through real, single-action observations."""
import pickle
import unittest

import numpy as np

from core.arch import ConceptGraph, Signal, SystemConfig, build_search_system
from core.arch.transition_replay import _combine
from probes.learning_quality_audit import BitsWorld, RandomActions, table
from probes.transition_replay_audit import offset_run


class TwoChannels:
    obs_dim = 2
    action_space = (0, 1)

    def __init__(self, seed, direction):
        self.direction = direction
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        self.x = self.rng.normal(size=2)
        return self.x.copy()

    def step(self, action):
        u = 2 * action - 1
        self.x = np.array([self.direction(self.t) * u, .5 * self.x[1] + u])
        self.t += 1
        return self.x.copy(), Signal(), False


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.direction = lambda t: 1
        self.system = build_search_system(
            lambda seed: TwoChannels(seed, self.direction),
            SystemConfig(steps_per_round=160, max_episode_steps=160, experience_frame_window=12),
            adaptive_replay=True, node_circuit_gpu=False, n_trees=2, robust_mad=0.)
        self.system.behavior = RandomActions(7)
        self.gate = self.system.world.replay_gate
        self.rows = []
        self.train()

    def train(self):
        self.system.begin_training_round()
        self.rows.extend(self.system.collect_round())
        return self.system.fit(self.rows)

    def test_restart_only_changed_output_and_keep_compatible_history(self):
        self.direction = lambda t: -1
        encoded = self.train()
        self.assertEqual(self.gate.report["first_check"], (1, 120))
        self.assertEqual(self.gate.report["restarted"], [0])
        self.assertEqual(self.gate.starts, {0: (1, 0)})
        live = self.system.world
        full = pickle.loads(pickle.dumps(live))
        full.fit(encoded)
        np.testing.assert_array_equal(live.weights[:, 1], full.weights[:, 1])
        self.assertFalse(np.allclose(live.weights[:, 0], full.weights[:, 0]))
        self.train()
        self.assertEqual(self.gate.starts, {0: (1, 0)})
        self.assertEqual(self.gate.report["restarted"], [])
        saved = live.weights.copy()
        report = dict(self.gate.report)
        self.system.fit(self.rows)
        self.system.evaluate(worlds=1)
        self.assertEqual(self.gate.report, report)
        np.testing.assert_array_equal(live.weights, saved)
        self.direction = lambda t: 1
        self.train()
        self.assertEqual(self.gate.starts, {0: (3, 0)})

    def test_short_shock_does_not_pass_both_halves(self):
        # A large change throughout training and the first half of the
        # check, followed by a recovery before the second half.
        self.direction = lambda t: -1 if t < 140 else 1
        self.train()
        self.assertEqual(self.gate.report["validation"], 40)
        self.assertFalse(self.gate.starts)

    def test_mid_batch_change_is_not_backdated_to_an_exact_change_point(self):
        self.direction = lambda t: 1 if t < 32 else -1
        self.train()
        self.assertEqual(self.gate.starts, {0: (1, 0)})
        self.assertGreater(self.gate.report["recent_mse"][0], 0.01)
        self.assertLess(self.gate.report["recent_mse"][0], self.gate.report["full_mse"][0])

    def test_reject_uncommitted_validation_before_consuming_batch(self):
        self.direction = lambda t: -1
        self.rows.extend(self.system.collect_round())
        encoded = self.system.encode_transitions(self.rows)
        encoded[-1].action ^= 1
        with self.assertRaisesRegex(ValueError, "recorded experience"):
            self.gate.review(self.system.experience_tree, encoded, self.system.world)
        self.assertEqual(self.gate.stop, 160)
        self.system.fit(self.rows)
        self.assertEqual(self.gate.starts, {0: (1, 0)})

    def test_no_trigger_from_repeated_rows_or_changed_rewards(self):
        for row in self.rows:
            row.signal = Signal(dopamine=-7., pain=15.)
        self.system.fit(self.rows)
        self.assertEqual(self.gate.stop, 160)
        self.direction = lambda t: -1
        batch = self.system.collect_round(40)
        encoded = self.system.encode_transitions(self.rows + batch)
        self.gate.review(self.system.experience_tree, encoded + encoded, self.system.world)
        self.assertEqual(self.gate.report["fresh"], 40)
        self.assertFalse(self.gate.starts)


class ConceptRecoveryTests(unittest.TestCase):
    def test_protect_existing_predictions_without_online_or_large_batches(self):
        order = np.arange(4)
        system = build_search_system(
            lambda seed: BitsWorld(seed, "choice", order),
            SystemConfig(max_episode_steps=256, max_history=0, experience_frame_window=8),
            concept_growth=True, node_circuit_gpu=False, n_trees=2)
        system.behavior = RandomActions(7)
        system.fit(system.collect_round(256))
        world, tree = system.world, system.experience_tree
        x, actions, expected = table("choice", order, False)
        original = world.predict_batch(x, actions)[:, 3]
        np.testing.assert_array_equal(original > 0, expected)
        # A policy producing only positive outcomes cannot distinguish
        # the underlying action rule from an unconditional positive fit.
        system.behavior.act = lambda state, history: int(state.as_array()[0] < 0)
        for size in (96, 16, 128):
            rows = system.collect_round(size)
            self.assertTrue(all(r.next_obs[3] == 1 for r in rows))
            system.fit(rows)
            self.assertEqual(world.replay_gate.report["checked"], size)
            self.assertIn(3, world.retained[0])
            np.testing.assert_allclose(world.predict_batch(x, actions)[:, 3], original)
        self.assertEqual(tree.concept_rounds[-1]["retained_columns"], [3])
        old = len(tree.frames)
        system.env_factory = lambda seed: BitsWorld(seed, "choice", order, reverse=True)
        rows = system.collect_round(96)
        self.assertEqual(set(tree.concept_values(old)), set(world.retained[1].roots))
        self.assertTrue(all(r.next_obs[3] == -1 for r in rows))
        system.fit(rows)
        self.assertNotIn(3, world.replay_gate.report["uncontested"])
        self.assertTrue(world.retained is None or 3 not in world.retained[0])

    def test_preserve_two_graph_revisions_with_history(self):
        groups = []
        for col in (0, 1):
            g = ConceptGraph()
            g.roots = [g.add("abs", g.add("input", value=col))]
            groups.append(([col], g, np.arange(1., 6.)[:, None] + col))
        columns, graph, w = _combine(groups, history_dim=1)
        self.assertEqual(columns, [0, 1])
        x = np.array([[-2., 5.], [9., -3.]])
        def design(basis):
            return np.column_stack((x, basis.columns(x), [2., 3.], np.ones(2)))
        np.testing.assert_allclose(design(graph) @ w, np.column_stack(
            [design(g) @ v for _, g, v in groups]))

    def test_failed_concepts_leave_only_a_probe_for_the_next_review(self):
        rounds = offset_run(7, True, 128)["rows"]
        self.assertEqual(rounds[3]["roots"], 0)
        self.assertTrue(rounds[4]["errors"])
        self.assertTrue(rounds[4]["replay"]["prior_graph"])
        self.assertEqual(rounds[4]["replay"]["restarted"], [2])
        self.assertGreater(rounds[4]["roots"], 0)
        self.assertFalse(rounds[5]["replay"]["prior_graph"])
        self.assertEqual(rounds[5]["recorded"], 256)
        self.assertFalse(rounds[5]["errors"])
