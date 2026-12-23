"""Consensus is measured per downstream question on the same pre-step proposals."""
import json
import pickle
import unittest
from unittest.mock import patch

from core.arch.residual_search import ResidualRuleSearch
from probes.demand_trajectory_probe import _ask, evaluate_holdout, summarize
from tests.test_operator_shadow_holdout import VariableWorld, fitted
from tests.test_rule_trajectory import active


def learner_with_offsets(*offsets):
    learner = ResidualRuleSearch(weighted_predictions=True)
    for index, offset in enumerate(offsets):
        term = ("add", "x0", float(offset))
        rule = learner._compile(term)
        learner.expressions[rule.rule_id] = term
        rule.status = "active"
        learner.recent[rule.rule_id].append(10. if not index else 1.)
    return learner


class DemandTrajectoryTests(unittest.TestCase):
    def test_one_read_can_resolve_direction_without_resolving_distance(self):
        learner = learner_with_offsets(.125, .375)
        before = pickle.dumps(learner)
        with patch.object(learner, "alternatives", wraps=learner.alternatives) as read:
            issued = _ask(learner, (2.,), 0., 1.75)
        read.assert_called_once()
        self.assertEqual(pickle.dumps(learner), before)
        self.assertEqual(issued["answers"],
                         dict(moves_right=True, reverses=False, larger_step=None))
        self.assertEqual(set(issued["possible"]["larger_step"]), {False, True})
        totals = summarize([dict(issued, observed=2.1), dict(issued, observed=2.5)])
        self.assertEqual(totals["mixed_answers"], 2)
        moving = totals["queries"]["moves_right"]
        self.assertEqual((moving["coverage"], moving["accuracy"]), (1., 1.))
        distance = totals["queries"]["larger_step"]
        self.assertEqual(distance["disagreements"], 2)
        self.assertIsNone(distance["accuracy"])
        for stats in distance["by_rule"].values():
            self.assertEqual(stats["correct_on_disputes"], 1)
            self.assertEqual(stats["pivotal"], 2)
        self.assertIsNone(issued["answers"]["larger_step"])

    def test_missing_and_single_predictions_are_not_agreements(self):
        rows = [_ask(learner_with_offsets(*args), (2.,), 3., 1.) for args in ((), (.125,))]
        self.assertEqual(rows[0]["positions"], {})
        self.assertIsNone(rows[0]["answers"]["moves_right"])
        self.assertTrue(rows[1]["answers"]["moves_right"])
        stats = summarize(rows)
        self.assertEqual((stats["no_rule"], stats["single"], stats["multiple"]), (1, 1, 0))
        self.assertIsNone(stats["queries"]["moves_right"]["coverage"])

    def test_three_rules_only_the_unique_dissent_is_pivotal(self):
        learner = learner_with_offsets(.125, .25, -.25)
        issued = _ask(learner, (2.,), 0., 1.)
        self.assertIsNone(issued["answers"]["moves_right"])
        scores = summarize([dict(issued, observed=2.1)])["queries"]["moves_right"]
        self.assertEqual([r["pivotal"] for r in scores["by_rule"].values()], [0, 0, 1])

    def test_real_actions_skip_warmup_and_terminal_without_learning(self):
        system = fitted(VariableWorld)
        active(system.world, 0, ("add", "x0", .25))
        active(system.world, 0, ("sub", "x0", .25))

        def snapshot():
            return pickle.dumps((system.world, system.memory, system.experience_tree,
                                 system._review_worlds, system._episode_counter))

        before = snapshot()
        report = evaluate_holdout(system, worlds=2, base=920000)
        self.assertEqual(snapshot(), before)
        self.assertTrue(report["unchanged"])
        self.assertEqual(report["steps"], 12)
        self.assertEqual([e["multiple"] for e in report["episodes"]], [2, 6])
        self.assertEqual(report["totals"]["queries"]["moves_right"]["disagreements"], 8)
        # The position is actually stationary. Both rules agree on a larger
        # displacement and are wrong, so agreement alone cannot imply accuracy.
        self.assertEqual(report["totals"]["queries"]["larger_step"]["accuracy"], 0.)
        json.dumps(report, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_holdout(system, worlds=1, base=system.config.seed)
