"""Online budget-miss diagnostics cannot issue forecasts or earn live credit."""
import json
import pickle
import unittest

import numpy as np

from core.arch import ResidualRuleSearch, TransitionOperatorConfig
from core.arch.world_rules import WorldRuleBank
from probes.operator_rejection_audit import RejectionAudit, ShadowTrial, _remaining_support_bound


def fixture(term, selected, *, incumbent=None):
    bank = WorldRuleBank(1, operator_config=TransitionOperatorConfig())
    learner = ResidualRuleSearch(target=0, window=4, confirmations=2, interval=100,
                                 operator_config=TransitionOperatorConfig())
    bank.learners = (learner,)
    for expr in ([incumbent] if incumbent else []) + [selected]:
        rule = learner._compile(expr)
        learner.expressions[rule.rule_id] = expr
        if expr == incumbent:
            rule.status = "active"
            learner.recent[rule.rule_id].append(1.)
    missed = dict(term=term, selected=(selected,), operators=(), selected_gains=(1.,),
                  rank=2, active_gain=0., gain=.5)
    trial = ShadowTrial(learner, missed, 1)
    return bank, trial


def stream(bank, n):
    for _ in range(n):
        out = np.zeros((1, 1))
        bank.apply(np.array([[2.]]), [0], out, learn=True)
        np.testing.assert_array_equal(out, [[0.]])
        bank.settle([2.], episode=5)


class OperatorRejectionTests(unittest.TestCase):
    def test_independent_winner_is_not_registered_or_credited_in_real_world(self):
        args = ("copy", "x0"), ("add", "x0", 3.)
        bank, trial = fixture(*args)
        control, _ = fixture(*args)
        with RejectionAudit().observe(bank, 1, [trial]):
            stream(bank, 8)
        stream(control, 8)
        self.assertEqual(pickle.dumps(bank), pickle.dumps(control))
        report = trial.report()
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["passed"])
        self.assertEqual(report["competition"], "wins")
        self.assertEqual(report["selected_status"], ["retired"])
        self.assertEqual(report["online"]["vs_tail"], 9.)
        self.assertEqual(report["online"]["candidate_mse"], 0.)

    def test_passes_but_loses_to_selected_winner(self):
        bank, trial = fixture(("add", "x0", 1.), ("copy", "x0"))
        with RejectionAudit().observe(bank, 1, [trial]):
            stream(bank, 8)
        self.assertTrue(trial.report()["passed"])
        self.assertEqual(trial.report()["competition"], "loses")
        self.assertEqual(trial.report()["selected_status"], ["active"])

    def test_real_incumbent_not_deployed_baseline_is_paired_comparator(self):
        bank, trial = fixture(("add", "x0", 1.), ("add", "x0", 4.),
                              incumbent=("copy", "x0"))
        with RejectionAudit().observe(bank, 1, [trial]):
            stream(bank, 8)
        report = trial.report()
        self.assertEqual(report["online"]["gain"], 3.)
        self.assertEqual(report["online"]["increment"], -1.)
        self.assertFalse(report["passed"])
        self.assertFalse(report["supported_gain"])

    def test_cancel_unresolved_and_refit_do_not_manufacture_evidence(self):
        bank, trial = fixture(("div", "x0", 0.), ("copy", "x0"))
        with RejectionAudit().observe(bank, 1, [trial]):
            bank.apply(np.array([[2.]]), [0], np.zeros((1, 1)), learn=True)
            bank.cancel()
            stream(bank, 6)
        report = trial.report()
        self.assertEqual(report["online"]["unresolved"], 6)
        self.assertEqual(report["online"]["gain"], 0.)
        self.assertEqual([b["samples"] for b in report["blocks"]], [4, 2])
        self.assertIsNone(report["passed"])
        self.assertLess(report["max_mean_over_se"], 3.)
        bank.refit()
        with self.assertRaisesRegex(AssertionError, "boundary"):
            trial.issue(bank.learners[0])

    def test_bound_only_rules_out_a_nonpositive_prefix_with_too_few_facts_left(self):
        self.assertAlmostEqual(_remaining_support_bound([-1.] * 58, 64), (384 / 58) ** .5)
        self.assertGreater(_remaining_support_bound([0.] * 54, 64), 3.)
        self.assertIsNone(_remaining_support_bound([1.] * 58, 64))
        self.assertIsNone(_remaining_support_bound([0.] * 64, 64))
        self.assertIsNone(_remaining_support_bound([], 64))

    def test_real_search_reports_only_budget_misses_after_the_discovery_fact(self):
        rng = np.random.default_rng(2201)
        bank = WorldRuleBank(1, operator_config=TransitionOperatorConfig())
        model = ResidualRuleSearch(target=0, window=12, width=6, interval=12, trials=3,
                                   confirmations=4, capacity=16, operator_config=TransitionOperatorConfig())
        bank.learners = (model,)
        trials = []
        with RejectionAudit().observe(bank, 1, trials):
            for i, x in enumerate(rng.uniform(.5, 1.5, (96, 4))):
                bank.apply(x[None, :3], [x[3]], np.zeros((1, 1)), learn=True)
                y = (x[0] + x[1]) * x[2] if i < 60 else (x[1] + x[2]) * x[3] + x[0]
                bank.settle([y], episode=0)
        self.assertTrue(any(t.complete for t in trials))
        self.assertEqual(len(trials), model.operator_bank.stats["local_budget"])
        for trial in trials:
            self.assertNotIn(trial.term, trial.selected)
            self.assertEqual(len(trial.rows), min(24, 96 - trial.born))
            if trial.rows:
                self.assertEqual(trial.rows[0]["step"], trial.born + 1)
