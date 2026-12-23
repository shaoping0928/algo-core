"""Weighted world forecasts retain per-rule factual credit and control review."""
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import build_search_system
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rules import ProductWorld, system_for


def active(learner, term, score=1.):
    rule = learner._compile(term)
    learner.expressions[rule.rule_id] = term
    rule.status = "active"
    learner.recent[rule.rule_id].extend([score] * learner.window)
    return rule


class WorldWeightedPredictionTests(unittest.TestCase):
    def test_factory_requires_residual_search_review_and_settled_refit(self):
        with self.assertRaisesRegex(ValueError, "residual_rules"):
            build_search_system(ProductWorld, world_rule_weighted_predictions=True)
        system = system_for(world_rule_weighted_predictions=True)
        bank = system.world.rule_bank
        self.assertTrue(all(m.weighted_predictions for m in bank.learners))
        self.assertFalse(bank.control.allowed())
        rows = system.encode_transitions(system.collect_round(32))
        system.world.fit(rows)
        bank.apply(np.ones((1, 2)), [1], np.zeros((1, 2)), learn=True)
        snapshot = pickle.dumps(system.world)
        with self.assertRaisesRegex(RuntimeError, "settle or cancel"):
            system.world.fit(rows)
        self.assertEqual(snapshot, pickle.dumps(system.world))
        bank.cancel()
        system.world.fit(rows)

    def test_shadow_ensemble_and_individual_losses_have_separate_owners(self):
        bank = WorldRuleBank(2, weighted_predictions=True, share=True)
        left, right = bank.learners
        first = active(left, ("copy", "x0"))
        second = active(left, ("copy", "x1"))
        solo = active(right, ("copy", "x0"))
        result = np.zeros((1, 2))
        bank.apply(np.array([[1., 6.]]), [0], result, learn=True)
        np.testing.assert_array_equal(result, np.zeros_like(result))
        feedback = bank.settle([2., 1.])
        json.dumps(feedback, allow_nan=False)
        self.assertEqual(set(feedback["selected"]), {1})
        self.assertEqual(feedback["selected"][1]["rule_id"], solo.rule_id)
        self.assertEqual(set(feedback["ensembles"]), {0})
        group = feedback["ensembles"][0]
        self.assertFalse(group["applied"])
        self.assertEqual(group["baseline"], 0.)
        self.assertAlmostEqual(group["prediction"], 3.5)
        self.assertAlmostEqual(group["gain"], 1.75)
        self.assertAlmostEqual(feedback["mse"], 1.125)
        self.assertAlmostEqual(feedback["baseline_mse"], 2.5)
        votes = {v["rule_id"]: v for v in group["votes"]}
        self.assertEqual(len(votes), 2)
        for rule, prediction, gain in ((first, 1., 3.), (second, 6., -12.)):
            vote = votes[rule.rule_id]
            self.assertEqual(vote["version"], rule.version)
            self.assertEqual(vote["expression"], rule.metadata["expression"])
            self.assertAlmostEqual(vote["weight"], .5)
            self.assertEqual(vote["prediction"], prediction)
            self.assertEqual(vote["gain"], gain)
            evidence = left.library.evidence_for(rule.rule_id, rule.version)
            self.assertEqual((evidence.tries, evidence.gain_sum), (1, gain))

    def test_frozen_batch_matches_scalar_with_different_resolved_votes_per_row(self):
        bank = WorldRuleBank(2, weighted_predictions=True)
        left, right = bank.learners
        active(left, ("div", "x0", "x1"), 3.)
        active(left, ("add", "x0", "x2"))
        active(right, ("copy", "x0"))
        inputs = np.array([[2., 2.], [4., 0.], [3., -1.]])
        actions = [0, 1, 1]
        background = np.full((3, 2), 9.)
        expected = np.array([
            [m.predict((*map(float, row), float(action)), 9.) for m in bank.learners]
            for row, action in zip(inputs, actions)
        ])
        self.assertEqual(expected[1, 0], 5.)
        result = background.copy()
        bank.apply(inputs, actions, result)
        np.testing.assert_array_equal(result, background)
        bank.control.trial_version = bank.control.version
        bank.apply(inputs, actions, result)
        self.assertTrue(bank.control.intervened)
        np.testing.assert_array_equal(result, expected)
        bank.control.trial_version = None
        bank.control.approved_version = bank.control.version
        snapshot = pickle.dumps(bank)
        result = background.copy()
        with patch.object(right, "predict", side_effect=AssertionError("single rule should batch")):
            bank.apply(inputs, actions, result)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(snapshot, pickle.dumps(bank))

    def test_collect_round_keeps_shadow_votes_out_of_single_rule_replay(self):
        system = system_for(world_rule_weighted_predictions=True)
        system.fit(system.collect_round(32))
        learner = system.world.rule_bank.learners[0]
        active(learner, ("copy", "x0"))
        active(learner, ("mul", "x0", -1.))
        row, = system.collect_round(1)
        feedback = row.info["rule_feedback"]
        self.assertFalse(feedback["selected"])
        combined = feedback["ensembles"][0]
        self.assertEqual(combined["prediction"], 0.)
        self.assertFalse(combined["applied"])
        frame = system.experience_tree.frames[-1]
        self.assertIsNone(frame.rule_uses)
        self.assertEqual(frame.prediction[0], combined["baseline"])

    def test_cancellation_and_invalid_target_do_not_leak_votes_into_next_issue(self):
        bank = WorldRuleBank(1, weighted_predictions=True)
        learner, = bank.learners
        active(learner, ("div", "x0", "x1"))
        solo = active(learner, ("copy", "x0"))
        bank.apply(np.array([[2., 4.]]), [0], np.zeros((1, 1)), learn=True)
        bank.cancel()
        bank.apply(np.array([[2., 4.]]), [0], np.zeros((1, 1)), learn=True)
        with self.assertRaisesRegex(ValueError, "finite"):
            bank.settle([float("nan")])
        self.assertEqual(learner.clock, 0)
        bank.apply(np.array([[2., 0.]]), [0], np.zeros((1, 1)), learn=True)
        feedback = bank.settle([2.])
        self.assertNotIn("ensembles", feedback)
        self.assertEqual(feedback["selected"][0]["rule_id"], solo.rule_id)
        self.assertEqual(feedback["mse"], 0.)

    def test_default_and_older_pending_checkpoint_keep_one_winner(self):
        bank = WorldRuleBank(1)
        self.assertIsNone(bank.control)
        learner, = bank.learners
        first = active(learner, ("copy", "x0"), 2.)
        active(learner, ("copy", "x1"))
        result = np.zeros((1, 1))
        bank.apply(np.array([[1., 6.]]), [0], result, learn=True)
        self.assertEqual(result[0, 0], 1.)
        del bank._votes
        del learner.weighted_predictions
        restored = pickle.loads(pickle.dumps(bank))
        feedback = restored.settle([1.])
        self.assertNotIn("ensembles", feedback)
        self.assertEqual(feedback["selected"][0]["rule_id"], first.rule_id)
