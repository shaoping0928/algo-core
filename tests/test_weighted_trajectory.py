"""Frozen ensemble forecasts and factual attribution use different evidence."""
from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch.reference import RidgeWorldModel
from core.arch.rule_trajectory import audit_rule_trajectories
from core.arch.world_rules import WorldRuleBank
from probes import rule_trajectory_audit as probe
from tests.test_rule_trajectory import active, row


def world_with_rules(*, weighted=True):
    world = RidgeWorldModel(1, (0,))
    world.weights = np.zeros((3, 1))
    world.rule_bank = WorldRuleBank(1, review=True, weighted_predictions=weighted)
    active(world, 0, ("add", "x0", 2.), score=3.)
    active(world, 0, ("copy", "x0"), score=1.)
    return world


class WeightedTrajectoryTests(unittest.TestCase):
    def test_weighted_recurrence_single_winner_and_each_ablation(self):
        world = world_with_rules()
        rows = [row(0, [2.], [3.25]), row(1, [3.25], [4.75])]
        before = pickle.dumps(world)
        report = audit_rule_trajectories(world, rows, horizons=(1, 2))
        self.assertEqual(pickle.dumps(world), before)
        self.assertFalse(report["control_allowed"])
        self.assertEqual(report["windows"], 1)
        lead, other = report["rules"]
        # The 3:1 blend adds 1.5 each step. The second step starts at 3.5,
        # independent of the observed intermediate target of 3.25.
        for h, winner, backup in [("1", 4., 2.), ("2", 6., 2.)]:
            actual = rows[int(h)-1].next_state.as_array()[0]
            comparison = report["weighted_vs_winner"][h]
            self.assertEqual(comparison["changed"], 1)
            self.assertEqual(comparison["improved"], 1)
            self.assertAlmostEqual(comparison["full_mse"], .25**2)
            self.assertAlmostEqual(comparison["winner_mse"], (winner - actual)**2)
            self.assertAlmostEqual(comparison["gain"], (winner - actual)**2 - .25**2)
            self.assertAlmostEqual(lead["horizons"][h]["without_mse"], (backup - actual)**2)
            self.assertAlmostEqual(other["horizons"][h]["without_mse"], (winner - actual)**2)
            self.assertAlmostEqual(other["horizons"][h]["full_mse"], .25**2)
        # The audit must leave the actual controller on its original background.
        self.assertEqual(world.predict_batch(np.array([[2.]]), np.array([0]))[0, 0], 0.)

    def test_single_remaining_vote_and_legacy_output(self):
        rows = [row(0, [2.], [3.])]
        world = world_with_rules()
        learner, = world.rule_bank.learners
        learner.library.retire(learner.library.macro_rules()[0].rule_id)
        result = audit_rule_trajectories(world, rows, horizons=(1,))
        self.assertEqual(result["weighted_vs_winner"]["1"]["changed"], 0)
        self.assertEqual(result["rules"][0]["horizons"]["1"]["full_mse"], 1.)
        legacy = audit_rule_trajectories(world_with_rules(weighted=False), rows, horizons=(1,))
        self.assertNotIn("weighted_vs_winner", legacy)
        self.assertEqual(legacy["rules"][1]["horizons"]["1"]["changed"], 0)

    def test_frozen_audit_uses_the_live_arbiter_after_prior_feedback(self):
        world = world_with_rules()
        bank = world.rule_bank
        bank.apply(np.array([[2.]]), [0], np.zeros((1, 1)), learn=True)
        bank.settle([3.75])
        learner, = bank.learners
        trace = {}
        expected = learner.predict((2., 0.), 0., trace=trace)
        self.assertEqual(len(trace["votes"]), 2)
        self.assertIsNone(trace["winner"])
        frozen = pickle.dumps(world)
        result = audit_rule_trajectories(world, [row(0, [2.], [expected])], horizons=(1,))
        self.assertEqual(pickle.dumps(world), frozen)
        stats = result["weighted_vs_winner"]["1"]
        self.assertEqual(stats["full_mse"], 0.)
        self.assertAlmostEqual(stats["winner_mse"], (4. - expected)**2)
        self.assertGreater(stats["gain"], 0.)

    def test_training_counts_one_ensemble_and_one_single_independently(self):
        world = world_with_rules()
        bank = world.rule_bank
        rows = []
        for _ in range(2):
            bank.apply(np.array([[2.]]), [0], np.zeros((1, 1)), learn=True)
            feedback = bank.settle([3.])
            rows.append(SimpleNamespace(info={"rule_feedback": feedback}))
            if len(rows) == 1:
                learner, = bank.learners
                learner.library.retire(learner.library.macro_rules()[0].rule_id)
        summary = probe._training_feedback(rows, True)
        self.assertEqual(summary["training_shadow_selections"], 1)
        self.assertEqual(summary["training_shadow_ensembles"], 1)
        self.assertEqual(summary["training_shadow_ensemble_votes"], 2)
        self.assertAlmostEqual(summary["training_shadow_ensemble_gain_sum"], 9. - .5**2)
        self.assertEqual(probe._training_feedback(rows[1:], False), {"training_shadow_selections": 1})

    def test_cli_uses_separate_output_even_with_regional_budget(self):
        args = ["audit", "--tasks", "MountainCar", "--seed", "22102", "--adaptive-proposals",
                "--regional-proposals", "--weighted-predictions"]
        with (patch("sys.argv", args), patch.object(probe, "run", return_value={"checkpoints": []}) as run,
              patch.object(Path, "mkdir"), patch.object(Path, "write_text", autospec=True) as write):
            probe.main()
        self.assertTrue(run.call_args.kwargs["weighted_predictions"])
        self.assertEqual(write.call_args.args[0], Path("results/transition_operators/weighted_control22102.json"))
