import json
import unittest

import numpy as np

from core.arch import Signal, SystemConfig, build_search_system
from core.arch.beam_feedback import BeamFeedback
from core.arch.beam_trace import BeamPrediction, BeamTrace
from core.arch.transition_kernel import TransitionKernel
from tests.test_search_monitor_integration import ActionWorld


def issue():
    return BeamTrace(.5, (1, 0, 0), {
        (1,): BeamPrediction((2.,), 15., "unpruned", None, 0),
        (1, 0): BeamPrediction((4.,), 7., "kept", 1., 1),
        (1, 1): BeamPrediction((6.,), 5., "cut_tie", 1., 1),
        (1, 0, 0): BeamPrediction((8.,), 4., "kept", 0., 0),
    })


def make_system():
    config = SystemConfig(max_episode_steps=4, horizon=2, epsilon=0., seed=38,
                          monitor_operations=True, experience_frame_window=2)
    return build_search_system(ActionWorld, config, node_circuit_gpu=False,
                               n_trees=3, ensemble_rounds=1, beam_width=3)


class BeamFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.kernel = TransitionKernel()
        self.beam = BeamFeedback(self.kernel)

    def step(self, step, action, reward, actual, *, trace=None, planned=True,
             episode=0, done=False, close=False):
        matches = self.beam.match(episode, step, action, trace, [0.], [actual], planned)
        args = (episode, step, action, trace, matches, Signal(dopamine=reward, pain=9., done=done))
        self.assertTrue(self.beam.commit(*args, close=done or close))
        self.assertFalse(self.beam.commit(*args, close=done or close))
        return matches

    def test_only_real_continuation_gets_credit_including_pruned_sibling(self):
        self.step(0, 1, 10., 2., trace=issue())
        row, = self.step(1, 1, 4., 7., planned=False)
        self.assertEqual(row["status"], "cut_tie")
        self.assertFalse(row["selected"] or row["planned"])
        self.assertEqual(row["mse"], 1.)
        self.assertEqual(row["gain"], 24.)
        self.assertEqual(self.step(2, 0, 2., 4., done=True), [])
        self.assertEqual(len(self.kernel.feedback), 2)
        self.assertEqual(self.kernel.feedback[1].gain, 24.)
        self.assertEqual(self.kernel.episodes[1].metadata["path"], (1, 1))
        reports = {r["status"]: r for r in self.beam.report()}
        self.assertEqual(reports["cut_tie"]["mae"], 0.)  # 4 + .5 * 2
        self.assertEqual(reports["unpruned"]["residual"], -2.5)  # 10 + .5 * 5 - 15
        self.assertEqual(reports["kept"]["matched"], 0)
        self.assertIsNone(reports["kept"]["mae"])
        self.assertEqual(self.beam.examples()[1]["target"], 5.)

    def test_budget_does_not_imply_terminal_and_missing_steps_break_the_chain(self):
        self.step(0, 1, 3., 2., trace=issue())
        self.assertTrue(self.step(1, 0, 1., 4., close=True)[0]["selected"])
        self.assertEqual(self.step(0, 0, 0., 0., episode=1, done=True), [])
        self.step(0, 1, 1., 1., episode=2, trace=issue())
        self.assertEqual(self.step(2, 0, 1., 1., episode=2, done=True), [])
        self.assertEqual(sum(r["matched"] for r in self.beam.report()), 3)
        self.assertFalse(any(r["labeled"] for r in self.beam.report()))
        self.assertTrue(all(r["target"] is None for r in self.beam.examples()))

    def test_multiple_origins_can_match_one_real_arrival_with_different_depths(self):
        self.step(0, 1, 1., 2., trace=issue())
        matches = self.step(1, 1, 2., 5., trace=issue(), done=True)
        self.assertEqual([r["start"] for r in matches], [0, 1])
        self.assertEqual(sum(r["labeled"] for r in self.beam.report()), 3)
        self.assertEqual([t.metadata["start"] for t in self.kernel.episodes], [0, 0, 1])

    def test_plain_reserve_does_not_reorder_previous_quota_ties(self):
        # One slot per action. Neither loser ties its own survivor, yet
        # both winners tie each other and were enumerated in reverse order.
        planner = make_system().planner
        planner.beam_width = 2
        args = np.array([1., 2., 1., 3.]), np.array([1, 1, 0, 0]), (0, 1)
        np.testing.assert_array_equal(planner._prune_indices(*args), [2, 0])
        np.testing.assert_array_equal(planner._prune_indices(*args, reserve=1), [2, 0])

    def test_system_commits_snapshots_and_frozen_evaluation_is_read_only(self):
        system = make_system()
        system.fit(system.collect_round(64))
        rows = system.collect_round(15)
        beam = system.beam_monitor
        self.assertEqual(sum(x["matched"] for x in beam.report() if x["depth"] == 1), 15)
        self.assertEqual(sum(x["labeled"] for x in beam.report() if x["depth"] == 1), 12)
        self.assertEqual(system.operation_monitor.report()["frames"], 79)
        archived = system.experience_tree.frames[64].search_feedback["beam"][0]
        rows[0].info["search_feedback"]["beam"][0]["state"][0] = -100
        self.assertNotEqual(archived["state"], [-100])
        snapshot = (beam.report(), beam.examples(), system.operation_monitor.report())
        json.dumps(snapshot, allow_nan=False)
        system.fit(rows)
        system.evaluate(worlds=2)
        self.assertEqual(snapshot, (beam.report(), beam.examples(), system.operation_monitor.report()))
        system.reset_run_state()
        self.assertFalse(system.beam_monitor.report())
        self.assertEqual(system.operation_monitor.report()["frames"], 0)
        self.assertIs(system.operation_monitor.kernel, system.planner.search_monitor.kernel)
