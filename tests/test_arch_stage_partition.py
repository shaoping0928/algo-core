"""Forward-only stage partition competition on anonymous observations."""
from dataclasses import replace
import unittest

import numpy as np
from core.arch import Signal, StageBridge, Transition
from core.arch.stage_partition import Partition, samples


def batch(first, column, reverse=False):
    rows = []
    for ep in range(first, first + 8):
        x = np.zeros(3)
        for step in range(11):
            y = x.copy()
            if step == 4:
                y[column] = 4.
            y[2] += -.1 if step <= 4 else .1
            signal = Signal(float(reverse), float(not reverse), step == 10)
            rows.append(Transition(x, 0, y, signal, ep, step))
            x = y
    return rows


class StagePartitionTests(unittest.TestCase):
    def test_single_episode_rounds_finish_one_frozen_trial(self):
        b = StageBridge(use_regime=False, partition_memory=True)
        b.fit(batch(0, 0))
        b.fit(batch(8, 1))
        pm = b.partition_memory
        frozen, models = pm.candidate, pm.forecasts
        first = batch(16, 1)[:11]
        b.fit(first)
        self.assertEqual(pm.report["status"], "insufficient")
        self.assertIs(pm.candidate, frozen)
        self.assertIs(pm.forecasts, models)
        b.fit(first)
        self.assertEqual(pm.report["episodes"], 1)
        b.fit(first + batch(17, 1)[:11])
        self.assertEqual((pm.report["episodes"], pm.report["samples"]), (2, 20))
        self.assertEqual(pm.report["status"], "promoted")
        self.assertIs(pm.live, frozen)
        self.assertEqual(pm._samples, 0)

    def test_unseen_action_still_advances_the_source(self):
        b = StageBridge(use_regime=False, partition_memory=True)
        b.fit(batch(0, 0))
        b.fit(batch(8, 1))
        # Every crossing uses an action with no fitted forecast.
        b.fit([replace(r, action=1) if r.step == 4 else r for r in batch(16, 1)])
        trial = b.partition_memory.report
        self.assertEqual(trial["samples"], 8 * 9)
        self.assertEqual(trial["status"], "promoted")

    def test_new_cut_waits_for_a_later_batch_and_rebuilds_segments(self):
        b = StageBridge(use_regime=False, partition_memory=True, rule_memory=True)
        b.fit(batch(0, 0))
        first = b.cut_schema()
        second = batch(8, 1)
        b.fit(second)
        candidate = b.partition_memory.report["proposed"]
        self.assertNotEqual(first, candidate)
        self.assertEqual(b.cut_schema(), first)
        self.assertNotIn("jump_1", b.transition_counts["start"])
        b.fit(second + batch(16, 1))
        report = b.partition_memory.report
        self.assertEqual((report["tested"], report["status"]), (candidate, "promoted"))
        self.assertEqual((report["episodes"], report["samples"]), (8, 80))
        self.assertEqual(b.cut_schema(), candidate)
        self.assertEqual(b.transition_counts["start"], {"jump_1": 16})
        self.assertEqual(b.transition_counts["jump_1"], {"done": 16})
        self.assertFalse(b._route_beliefs)

    def test_bad_trial_fails_and_reward_labels_do_not_select_cuts(self):
        reports = []
        for reverse in (True, False):
            b = StageBridge(use_regime=False, partition_memory=True)
            for i, col in enumerate((0, 1, 0)):
                b.fit(batch(8*i, col, reverse))
            reports.append(b.partition_memory.report)
            self.assertIn("jump_0", b.admitted)
            self.assertEqual(reports[-1]["status"], "retained")
        self.assertEqual(reports[0], reports[1])

    def test_use_stage_before_crossing_and_reset_at_episode_start(self):
        b = StageBridge(use_regime=False, partition_memory=True)
        rows = batch(0, 0)
        b.fit(rows)
        ids = b.partition_memory.live.labels(b, rows)
        self.assertEqual(ids[4], (0, "start"))
        self.assertEqual(ids[5], (0, "jump_0"))
        self.assertEqual(ids[11], (0, "start"))
        self.assertFalse(samples({0: rows[1:11]}))
        self.assertFalse(samples({0: rows[:11]}, after=0))

    def test_repeated_window_and_evaluation_are_read_only(self):
        b = StageBridge(use_regime=False, partition_memory=True)
        b.fit(batch(0, 0))
        b.fit(batch(8, 1))
        report = b.partition_memory.report.copy()
        b.fit(batch(8, 1))
        with b.evaluation():
            b.begin_episode()
            b.observe_step(np.zeros(3), np.ones(3), Signal(done=True), True)
            with self.assertRaises(RuntimeError):
                b.fit(batch(16, 1))
        self.assertEqual(report, b.partition_memory.report)
        b.fit(batch(16, 1)[:11])
        self.assertEqual(b.partition_memory.report["status"], "insufficient")
        self.assertIn("jump_0", b.admitted)

    def test_projection_used_by_cut_retains_its_identity(self):
        b = StageBridge()
        b._obs_dim = 2
        b._jump_thresholds = np.array([1., 1.])
        b._regime_pred = (2, False, .5)
        b.admitted = {"regime_enter": 1.}
        b._lead_proj = np.eye(2)
        original = Partition.capture(b)
        b._lead_proj = np.array([[0., 3.], [1., 2.]])
        original.install(b)
        self.assertEqual(original.schema, b.cut_schema())
        np.testing.assert_array_equal(b._lead_proj[:, 1], [3., 2.])
        b._lead_proj = None
        original.install(b)
        self.assertEqual(original.schema, b.cut_schema())
        self.assertEqual(b._detect_signals(np.zeros(2), np.array([.6, 0.]), Signal()),
                         ("regime_enter",))

    def test_rejected_regime_cannot_pin_a_projection(self):
        b = StageBridge()
        b._obs_dim = 2
        b._jump_thresholds = np.ones(2)
        b._regime_pred = (2, False, .5)
        b._lead_proj = np.eye(2)
        b.admitted = {"done": 1.}
        original = Partition.capture(b)
        b._lead_proj = None
        original.install(b)
        self.assertIsNone(b._regime_pred)
        self.assertFalse(original.needs_projection())
