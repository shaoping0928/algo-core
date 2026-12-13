"""Check entry forecasts against actual survivor paths and committed actions."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import ConceptGraph, SequenceSearchPlanner, Signal, StageBridge, State
from core.arch.stage_entry import EntryForecast, EntryTrial, ExitSplit
from probes.entry_advisor import EntryAdvisor


class Branches:
    def predict_batch(self, states, actions, histories):
        # The first control is stored until the third step's crossing.
        t, x = states.T
        return np.column_stack((t + np.where(t == 2, 4., 1.), np.where(t == 0, actions, x)))

    def decision_batch(self, states):
        return np.zeros(len(states)), -states[:, 1] * .001


def setup(median):
    b = StageBridge()
    b.read_only = True
    b._obs_dim = b._ext_dim = 2
    b._jump_thresholds = np.array([2., 2.])
    b.admitted = {"jump_0": 1.}
    planner = SequenceSearchPlanner(stage_bridge=b, horizon=3, max_horizon=3, step_stride=2,
                                    fine_steps=1, value_weight=1., stage_bonus_weight=.05)
    g = ConceptGraph()
    g.roots = [g.add("abs", g.add("input", value=1 if median else 3))]
    prior = ExitSplit(-1, 0., np.array([[.5, .5]]))
    split = ExitSplit(9 if median else 8, .5, np.eye(2))
    m = EntryForecast(("a", "b"), 20, prior, prior, split)
    trial = EntryTrial(0, b, g, True, {"jump_0": m})
    system = SimpleNamespace(planner=planner, experience_tree=SimpleNamespace(frames=[]))
    adv = EntryAdvisor(system, "validated")
    adv.active, adv.trial = True, trial
    adv.rules = {"jump_0": (m, np.array([0., 1.]))}
    adv.begin()
    return planner, adv


def plan(planner):
    return planner.plan(State(np.zeros(2)), Branches(), Branches(), None, (0, 1), np.zeros(0))


class AdvisorTests(unittest.TestCase):
    def test_two_lags_across_short_passages_and_imagined_branches(self):
        for median in (True, False):
            _, adv = setup(median)
            graph = ConceptGraph()
            graph.roots = [graph.add("input", value=5)]  # Second feature two frames back.
            adv.trial = replace(adv.trial, lag=2, graph=graph)
            model, _ = adv.rules["jump_0"]
            adv.observe(np.zeros(2), np.array([4., 1.]), Signal(), False)
            adv.observe(np.array([4., 1.]), np.array([8., 0.]), Signal(), False)
            previous = [[0., 0.], [4., 1.]]
            np.testing.assert_array_equal(adv.previous, previous)
            arrival = np.array([[12., 0.]])
            segment = np.array([[[8., 0.]]])
            branch = adv.probabilities(model, segment, arrival)[2]
            np.testing.assert_array_equal(branch, [0 if median else 1])

            # A five-step fork gives the median three branch-specific frames.
            branches = np.broadcast_to(segment, (5, 2, 2)).copy()
            branches[:, 1, 1] = 1.
            pair = np.repeat(arrival, 2, axis=0)
            np.testing.assert_array_equal(adv.probabilities(model, branches, pair)[2], [0, 1])
            np.testing.assert_array_equal(adv.previous, previous)
            adv.begin()
            np.testing.assert_array_equal(adv.probabilities(model, segment, arrival)[2], [0])

    def test_retained_paths_use_actual_order_and_previous_passage(self):
        for median in (True, False):
            planner, adv = setup(median)
            self.assertEqual(plan(planner).first_action, 0)
            planner.entry_advisor = adv
            self.assertEqual(plan(planner).first_action, 1)
            self.assertEqual(adv.stats["reranked"], 1)
            self.assertEqual(adv.changes[0]["before"], 0)
            self.assertEqual(adv.changes[0]["after"], 1)
            self.assertEqual(adv.trail, [])
            self.assertEqual(adv.trial.detector._step_index, 0)
            adv.rules["jump_0"][1][:] = [1., 0.]
            self.assertEqual(plan(planner).first_action, 0)

    def test_real_history_reset_and_no_score_without_crossing(self):
        planner, adv = setup(True)
        planner.entry_advisor = adv
        for _ in range(4):
            adv.observe(np.zeros(2), np.zeros(2), Signal(), False)
        self.assertEqual(plan(planner).first_action, 0)
        adv.observe(np.zeros(2), np.array([4., 0.]), Signal(), False)
        self.assertEqual(adv.trail, [])
        self.assertEqual(plan(planner).first_action, 1)
        adv.begin()
        self.assertIsNone(adv.previous)
        adv.trial.detector._jump_thresholds[:] = 100.
        self.assertEqual(plan(planner).first_action, 0)
        adv.active = False
        self.assertEqual(plan(planner).first_action, 0)
