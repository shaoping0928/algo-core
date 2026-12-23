"""No lookahead or changes in control during operator retirement tracking."""
import json
import pickle
import unittest

import numpy as np

from core.arch import ResidualRuleSearch, TransitionOperatorConfig
from core.arch.world_rules import WorldRuleBank
from probes.operator_retirement_audit import RetirementAudit, RuleTrace, _qualifies, _replay


def observations(increments):
    return [dict(revision=1, step=i+1, gain=d, increment=d, live_loss=2.)
            for i, d in enumerate(increments)]


class RetirementAuditTests(unittest.TestCase):
    def test_resume_starts_after_observation_and_stops_after_counterexample(self):
        rows = observations([1.] * 8 + [-5., 1.])
        result = _replay(rows, 4, 2)
        self.assertEqual(result["always"]["calls"], 10)
        self.assertEqual(result["recent"]["ranges"], [(5, 9)])
        self.assertEqual(result["revalidate"]["ranges"], [(9, 9)])
        self.assertEqual(result["revalidate"]["wins"], 0)
        self.assertAlmostEqual(result["revalidate"]["mse"], 2.5)
        self.assertEqual(_replay(rows[:8], 4, 2)["revalidate"]["calls"], 0)

    def test_strict_arm_needs_two_positive_windows_and_same_version(self):
        rows = observations([1.] * 8)
        self.assertTrue(_qualifies(rows, 4, 2))
        rows[0]["gain"] = -4.
        self.assertFalse(_qualifies(rows, 4, 2))
        rows[0]["gain"] = 1.
        rows[-1]["revision"] = 2
        self.assertFalse(_qualifies(rows, 4, 2))
        with self.assertRaises(ValueError):
            _replay(rows, 4, 2)

    def test_run_to_retirement_and_continue_without_issuing_or_recrediting(self):
        cfg = TransitionOperatorConfig()
        def fixture():
            bank = WorldRuleBank(1, operator_config=cfg)
            model = ResidualRuleSearch(target=0, window=4, interval=100, capacity=4,
                                       confirmations=2, operator_config=cfg)
            bank.learners = (model,)
            term = ("copy", "x0")
            trial = model._compile(term)
            model.expressions[trial.rule_id] = term
            return bank, model, trial

        bank, m, trial = fixture()
        control, _, _ = fixture()

        def run(source):
            source.apply(np.array([[1.]]), [0], np.zeros((1, 1)), learn=True)
            source.cancel()
            for value in [1.] * 8 + [0.] * 4 + [1.] * 12:
                actions = np.zeros((1, 1))
                source.apply(np.array([[1.]]), [0], actions, learn=True)
                self.assertEqual(actions[0, 0], 0.)
                source.settle([value], episode=5)

        monitor = RetirementAudit(targets=(0,))
        trace = monitor.traces[0] = RuleTrace(m, trial)
        with monitor.observe(bank, 1):
            run(bank)
        run(control)
        self.assertEqual(pickle.dumps(bank), pickle.dumps(control))
        result = trace.report()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["verified"], 8)
        self.assertEqual(result["retired"], 11)
        self.assertLess(result["exit_recent_sum"], 0.)
        self.assertGreater(result["exit_lifetime_mean"], 0.)
        self.assertTrue(result["archived_at_end"])
        self.assertFalse(result["became_operator"])
        self.assertEqual(result["after"][0]["n"], 13)
        self.assertEqual(result["after"][0]["selected"], 0)
        self.assertEqual(len(result["trace"]), 24)
        self.assertEqual(trace.evidence.tries, 11)
