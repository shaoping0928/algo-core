"""Causal frame updates, passage closure and handoff to full replay."""
import pickle
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, State, SystemConfig, build_search_system
from core.arch.online_transition import OnlineTransition
from core.arch.reference import RidgeWorldModel
from core.arch.types import Transition
from probes.learning_quality_audit import RandomActions
from probes.transition_replay_audit import offset_run
from tests.test_arch_transition_replay import TwoChannels


class OnlineTests(unittest.TestCase):
    def simulate(self, *, cut=False, recover=False):
        tree = ExperienceTree(frame_window=4)
        model = RidgeWorldModel(1, (0, 1))
        model.weights = np.array([[0.], [-1.], [1.], [0.]])
        learner = OnlineTransition()
        obs = np.zeros(1)
        for step in range(70):
            action = step % 2
            state = State(obs)
            forecast = model.predict_batch(obs[None], [action])[0]
            direction = -1 if 32 <= step and not (recover and step >= 48) else 1
            after = np.array([direction * (2*action - 1.)])
            row = Transition(obs, action, after, Signal(), step=step)
            tree.append(row, prediction=forecast, cut="event" if cut and step == 55 else None)
            for _ in range(2):
                learner.observe(tree.frames[-1], state, np.zeros(0), model)
            obs = after
        self.assertEqual(learner.count, 70)
        return learner, tree

    def test_only_subsequent_forecasts_change(self):
        for cut, end in ((False, 63), (True, 55)):
            learner, tree = self.simulate(cut=cut)
            self.assertEqual(len(learner.events), 1)
            event = learner.events[0]
            self.assertEqual(event["accepted"], (0, end))
            self.assertEqual(event["boundary"], cut)
            self.assertEqual(tree.frames[end].error, 2.)
            self.assertLess(tree.frames[end+1].error, 1e-5)

    def test_boundary_cannot_bypass_later_evidence(self):
        learner, _ = self.simulate(cut=True, recover=True)
        self.assertEqual(learner.checks, 1)
        self.assertFalse(learner.events)

    def test_evaluation_and_reencoding_cannot_supply_training_evidence(self):
        system = build_search_system(
            lambda seed: TwoChannels(seed, lambda t: 1 if t < 80 else -1),
            SystemConfig(steps_per_round=160, max_episode_steps=160, max_history=2),
            online_transition=True, n_trees=2, node_circuit_gpu=False)
        system.behavior = RandomActions(7)
        rows = system.collect_round(80)
        system.fit(rows)
        system.collect_round(90)
        learner = system.world.replay_gate.online
        self.assertTrue(learner.pending)
        saved = pickle.dumps(learner)
        weights = system.world.weights.copy()
        system.evaluate(worlds=1)
        system.encode_transitions(rows)
        self.assertEqual(pickle.dumps(learner), saved)
        np.testing.assert_array_equal(system.world.weights, weights)

    def test_mixed_batch_preserves_only_validated_column(self):
        rounds = offset_run(7, True, 128, online=True)["rows"]
        row = rounds[3]
        self.assertEqual(row["errors"], list(range(128, 160)))
        self.assertEqual(row["roots"], 0)
        self.assertEqual(row["retained"], [row["target"]])
        self.assertFalse(rounds[4]["errors"])
        self.assertFalse(rounds[4]["retained"])

    def test_single_level_feedback_does_not_shift_both_candidates(self):
        rounds = offset_run(7, True, 64, online=True, restore=192, policy=True)["rows"]
        row = rounds[3]
        self.assertTrue(row["events"][0]["anchored"])
        np.testing.assert_allclose(row["trace"][96]["predictions"], [-1., -1.], atol=1e-5)
        self.assertFalse(set(range(128, 192)).intersection(row["misses"]))

    def test_constant_success_preserves_previously_predictive_column(self):
        rounds = offset_run(7, True, 4096, online=True, policy=True)["rows"]
        self.assertFalse(rounds[3]["roots"])
        for row in rounds[3:]:
            self.assertEqual(row["retained"], [row["target"]])
            self.assertFalse(row["errors"])
            self.assertFalse(row["events"])
            self.assertEqual(row["reward"], 256.)
