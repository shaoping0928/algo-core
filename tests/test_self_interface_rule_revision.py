"""Scope of evidence in the shadow rule-revision experiments."""
from dataclasses import replace
import json
import unittest

import numpy as np

from core.self_interface.intrinsics import SnapshotView
from core.self_interface.residual import ResidualTracker
from probes.self_growing_revision_trace import branch_trial, simulate
from probes.self_interface_rule_revision import RevisionTrial, TARGET, frozen_predict


class RuleRevisionTests(unittest.TestCase):
    def setUp(self):
        self.trial = RevisionTrial(3)
        self.tracker = ResidualTracker()

    def issue(self, clock, x):
        snapshot = SnapshotView(clock=clock, version=clock, core={"observation": x})
        request = dict(clock=clock, state_version=clock, target=TARGET, source="candidate",
                       value=x, horizon=1, action_id=0, capability_id="forecast_full",
                       capability_version="1")
        record, = self.tracker.issue([request], snapshot)
        return self.trial.issue(snapshot, record)

    def fact(self, clock, x, action=0):
        snapshot = SnapshotView(clock=clock + 1, core={"observation": x})
        report, = self.tracker.settle(snapshot, executed_action=action)
        return report

    def test_mismatch_and_wrong_origin_cannot_supply_credit(self):
        x = np.array([1., 2., 3.])
        self.issue(0, x)
        self.assertIsNone(self.trial.settle(self.fact(0, x, action=1), 0))
        self.issue(1, x)
        report = self.fact(1, x)
        with self.assertRaises(ValueError):
            self.trial.settle(replace(report, capability_version="2"), 0)
        with self.assertRaises(RuntimeError):
            self.trial.settle(report, 0)
        self.assertTrue(all(not m.history and m.clock == 0 for m in self.trial.bank.learners))

    def test_new_rule_closes_two_future_windows_and_runs_without_history(self):
        rng = np.random.default_rng(27)
        for i, x in enumerate(rng.uniform(-2, 2, (96, 3))):
            # No trial may change a prediction while gathering its own evidence.
            np.testing.assert_array_equal(self.issue(i, x), x)
            y = x.copy()
            y[0] += x[1]
            self.trial.settle(self.fact(i, y), 0)
        expressions = json.loads(json.dumps(self.trial.export()))
        self.assertTrue(expressions[0])
        self.assertEqual(expressions[1:], [[], []])
        x = rng.uniform(-4, 4, (32, 3))
        y = x.copy()
        y[:, 0] += x[:, 1]
        pred = frozen_predict(expressions, x, np.zeros(len(x)), x)
        np.testing.assert_allclose(pred, y, rtol=0, atol=1e-12)
        self.assertTrue(all(m.clock == 96 for m in self.trial.bank.learners))

    def test_revision_uses_a_verified_parent_and_fresh_facts(self):
        row = simulate("extend", seed=19, revise=True)
        install, = [e for e in row["events"] if e["instruction"].get("installed") == row["final"]]
        self.assertEqual(install["instruction"]["anchor"], row["old"])
        self.assertNotEqual(row["old"], row["final"])
        promoted, = [e for e in row["events"] if row["final"] in e["promoted"]]
        self.assertGreaterEqual(promoted["frame"] - install["frame"], 4)
        self.assertEqual(row["frozen"]["exact"], 256)

    def test_conditional_node_executes_without_training_memory(self):
        row = branch_trial(seed=3, split=True)
        self.assertGreater(row["initial"]["mae"], 0.)
        self.assertEqual(row["frozen"]["exact"], 128)


if __name__ == "__main__":
    unittest.main()
