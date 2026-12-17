"""A model can distinguish actions while its distinctions are untrustworthy."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import SearchMonitor, SearchMonitorConfig, SequenceSearchPlanner, Signal, State
from core.arch.nodes import Node, NodeBank
from core.arch.search_monitor import ACTION, OFF, STATE


class Forecasts:
    signal_weights = True
    signal_reference = (.5, .5)
    signal_version = 1

    def predict_signal_batch(self, states, actions, histories):
        raw = .8 * (actions == 1)
        return raw, raw


def make_monitor():
    bank = NodeBank([Node(0, "x", "observed", 0, 1, True)])
    return SearchMonitor(SearchMonitorConfig(control=True, window=3, min_episodes=2), bank)


def outcome(view, action, *, flipped=False):
    signal = Signal(dopamine=1. if flipped else .8 * action, done=bool(flipped and action))
    return view.feedback(action, signal, planned=True, controlled=any(view.modes))


class SearchMonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = make_monitor()
        self.world = Forecasts()
        self.state = State([1])

    def view(self):
        return self.monitor.preview(self.world, self.state, (1, 0), None)

    def episode(self, ep, flipped=False):
        before = self.view()
        for action in (0, 1):
            record = outcome(before, action, flipped=flipped)
            self.assertTrue(self.monitor.observe(ep, action, record, close=action == 1))
            self.assertFalse(self.monitor.observe(ep, action, record, close=True))
            if action == 0:
                self.assertEqual(self.view(), before)

    def test_evidence_is_factual_episode_weighted_and_expires(self):
        self.assertEqual(self.view().modes, (OFF, OFF))
        self.episode(0)
        self.assertEqual(self.view().modes, (OFF, OFF))
        self.episode(1)
        self.assertEqual(self.view().modes, (ACTION, STATE))
        self.assertFalse(self.state.node_values)
        old = self.view()
        self.world.signal_reference = (.3, .3)
        self.assertEqual(self.view().modes, (OFF, OFF))
        self.world.signal_reference = (.5, .5)
        for ep in range(2, 5):
            self.episode(ep, flipped=True)
        self.assertEqual(self.view().modes, (OFF, ACTION))
        self.assertEqual(old.modes, (ACTION, STATE))
        self.assertEqual(self.monitor.report()["episodes"], 3)
        self.assertEqual(self.monitor.report()["settled"], 10)
        self.assertEqual(self.monitor.kernel.stats("search.reward").feedback_count, 10)
        for trial, feedback in zip(self.monitor.kernel.episodes, self.monitor.kernel.feedback):
            self.assertTrue({"prediction", "actual", "mode", "error"}.isdisjoint(trial.state_before.values))
            mode = trial.result.outputs["mode"]
            self.assertEqual(feedback.gain, (0., feedback.metadata["state_gain"],
                                             feedback.metadata["raw_gain"])[mode])
        for head in ("reward", "done"):
            loss = self.monitor.report()["mse"][head]
            self.assertAlmostEqual(loss["reference"] - loss["selected"],
                                   self.monitor.kernel.stats("search." + head).gain_sum / 10)

    def test_one_long_episode_does_not_drown_independent_evidence(self):
        view = self.view()
        for step in range(50):
            self.monitor.observe(0, step, outcome(view, 0), close=step == 49)
        self.assertEqual(self.view().modes, (OFF, OFF))
        self.episode(1, flipped=True)
        self.assertEqual(self.view().heads[0].episodes, 2)
        self.assertEqual(self.view().modes[0], OFF)

    def test_deeper_beam_uses_each_predecessor_and_its_own_history(self):
        self.episode(0)
        self.episode(1)
        view = self.view()
        states = np.array([[1.], [2.]])
        actions = np.array([1, 0])
        histories = np.array([[2., 1.], [5., 3.]])

        class Rollout:
            def predict_signal_batch(self, states, actions, histories):
                return states[:, 0] + actions, .1 * (histories[:, 0] + actions)

        count = self.monitor.settled
        reward, done = self.monitor.signals(view, Rollout(), states, actions, histories)
        np.testing.assert_allclose(reward, [2., 2.])
        np.testing.assert_allclose(done, [.25, .55])
        self.assertEqual(self.monitor.settled, count)

    def test_action_means_keep_ragged_and_missing_histories_with_their_states(self):
        class Rollout:
            def predict_signal_batch(self, states, actions, histories):
                history_value = 0. if histories is None else np.array(
                    [0. if h is None else sum(h) for h in histories])
                prediction = states[:, 0] + actions + history_value
                return prediction, prediction / 100.

        root = self.monitor.preview(self.world, self.state, (9, 2, 7), None)
        states = np.array([[10.], [20.], [30.], [40.]])
        actions = np.array([7, 2, 9, 2])
        histories = [np.array([1.]), None, (), [2., 4., 8.]]
        base = np.array([11., 20., 30., 54.])
        expected = {STATE: base + 6., ACTION: base + actions}
        for modes in ((STATE, STATE), (ACTION, STATE), (STATE, ACTION)):
            with self.subTest(modes=modes):
                reward, done = self.monitor.signals(
                    replace(root, modes=modes), Rollout(), states, actions, histories)
                np.testing.assert_allclose(reward, expected[modes[0]])
                np.testing.assert_allclose(done, expected[modes[1]] / 100.)
        reward, done = self.monitor.signals(
            replace(root, modes=(STATE, ACTION)), Rollout(), states, actions, None)
        np.testing.assert_allclose(reward, states[:, 0] + 6.)
        np.testing.assert_allclose(done, (states[:, 0] + actions) / 100.)

    def test_constant_forecasts_preserve_original_multistep_quota_ties(self):
        class Flat(Forecasts):
            def predict_batch(self, states, actions, histories):
                return 10 * states + actions[:, None]

            def predict_signal_batch(self, states, actions, histories):
                return np.ones(len(actions)), np.zeros(len(actions))

        class Values:
            def predict_batch(self, states):
                return np.zeros(len(states)), (states[:, 0] == 11).astype(float)

        self.world = Flat()
        self.world.signal_reference = (0., 0.)
        for ep in range(2):
            record = self.view().feedback(0, Signal(dopamine=1.), planned=True, controlled=False)
            self.monitor.observe(ep, 0, record, close=True)
        self.assertEqual(self.view().modes, (STATE, OFF))
        for horizon in (1, 2):
            planner = SequenceSearchPlanner(horizon=horizon, max_horizon=horizon, step_stride=1,
                                            value_weight=1., value_aggregation="terminal", beam_width=2)
            planner.search_monitor = self.monitor
            args = (self.state, self.world, Values(), None, (0, 1), None)
            self.monitor.control = False
            expected = planner.plan(*args)
            self.monitor.control = True
            result = planner.plan(*args)
            self.assertEqual(result.first_action, expected.first_action)
            self.assertEqual(result.cost, expected.cost)
            self.assertEqual(result.components["monitor_tied_actions"], horizon)
