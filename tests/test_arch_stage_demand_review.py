"""Real entry states select a demand. Only later committed evidence can authorize it."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import Signal, StageBridge, SequenceSearchPlanner, State, build_search_system
from core.arch.stage_bridge import StageMacroEdge
from core.arch.stage_values import ArrivalValue


def graph():
    bridge = StageBridge(demand_review=True, reward_mode="first")
    bridge._obs_dim = bridge._ext_dim = 2
    bridge._medians = np.zeros(2)
    bridge._jump_thresholds = np.full(2, .5)
    bridge.admitted = {"jump_0": 1., "jump_1": 1.}
    bridge._stage_edges["start"] = [
        StageMacroEdge("start", "jump_0", 0, .5, True, 5., 1., 4),
        StageMacroEdge("start", "jump_1", 1, .5, True, 1., 1., 4),
    ]
    return bridge


class DemandReviewTests(unittest.TestCase):
    def test_non_stage_system_rejects_a_silent_noop(self):
        with self.assertRaisesRegex(ValueError, "stage search"):
            build_search_system(None, stage_search=False, stage_demand_review=True)

    def test_unmet_alternative_collects_credit_only_from_real_crossings(self):
        b = graph()
        entry, target = np.array([1., 0.]), np.ones(2)
        for _ in range(2):
            b.begin_episode(entry)
            self.assertEqual(b.demand.stage_signal, "jump_1")
            self.assertEqual(b.stage_bonus(target[None])[0], 0.)
            b.record_decision(entry, 1, {1: target})
            b.observe_step(entry, target, Signal(dopamine=1.), False, action=1)
        b.begin_episode(np.zeros(2))
        # The other exit promises more, but has never been verified.
        self.assertEqual(b.demand.stage_signal, "jump_1")
        self.assertGreater(b.stage_bonus(target[None])[0], 0.)
        self.assertEqual(b.factor_evidence(b.demand).support, 2)
        old = b.demand
        with b.evaluation():
            b.begin_episode(target)
            self.assertIsNone(b.demand)
            b.begin_episode(entry)
            self.assertGreater(b.stage_bonus(target[None])[0], 0.)
            b.observe_step(entry, target, Signal(), False)
        self.assertIs(b.demand, old)
        self.assertEqual(b.factor_evidence(b.demand).support, 2)
        b._jump_thresholds[0] += .1
        b.begin_episode(entry)
        self.assertIsNone(b.factor_evidence(b.demand))
        self.assertEqual(b.stage_bonus(target[None])[0], 0.)

    def test_review_does_not_borrow_the_following_stage_condition(self):
        b = graph()
        first = StageMacroEdge("start", "regime_enter", None, 0., False, 2., 1., 4,
                               4, 4, ArrivalValue(4, 2., 0.))
        later = StageMacroEdge("regime_enter", "jump_1", 1, .5, True, 6., 1., 4)
        b._default_demand = b.plan_stage("start")
        b._stage_edges = {"regime_enter": [later]}
        b._continuations = {"start": [first]}
        b.begin_episode(np.zeros(2))
        self.assertIsNone(b.demand)
        b.admitted["regime_enter"] = 1.
        b._regime_pred = (0, False, .25)
        b._boundary_goals = {"regime_enter": (0, True, np.nextafter(.25, np.inf), False)}
        # The first crossing has zero advantage in isolation. The second hop
        # gives it value while keeping the first hop's own predicate.
        entry = np.array([.25, 0.])
        b.stage_horizon = 1
        b.begin_episode(entry)
        self.assertIsNone(b.demand)
        b.stage_horizon = 2
        b.begin_episode(entry)
        self.assertEqual((b.demand.source_stage, b.demand.stage_signal, b.demand.factor_id),
                         ("start", "regime_enter", 0))
        self.assertFalse(b.factor_satisfied(entry[None])[0])
        self.assertGreater(b.demand.utility, 0.)
        self.assertEqual(b.stage_bonus(np.ones((1, 2)))[0], 0.)
        self.assertIsNone(first.factor_id)
        self.assertEqual(b.observe_step(entry, np.array([.4, 0.]), Signal(), False),
                         ("regime_enter",))
        self.assertEqual((b.demand.source_stage, b.demand.stage_signal, b.demand.factor_id),
                         ("regime_enter", "jump_1", 1))

    def test_abstain_if_no_supported_positive_first_hop(self):
        b = graph()
        best, other = b._stage_edges["start"]
        b._stage_edges["start"] = [replace(best, success_prob=.1), replace(other, mean_return=-1.)]
        b.begin_episode(np.zeros(2))
        self.assertIsNone(b.demand)
        self.assertEqual(b.stage_bonus(np.ones((1, 2)))[0], 0.)

    def test_boundary_uses_existing_value_but_earns_local_credit_before_control(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return np.column_stack((np.where(actions, .4, .25), actions))

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), -.01 * states[:, 1]

        b = graph()
        b._stage_edges.clear()
        b.admitted = {"regime_enter": 1.}
        b._regime_pred = (0, False, .25)
        b._boundary_goals = {"regime_enter": (0, True, np.nextafter(.25, np.inf), False)}
        b._continuations["start"] = [
            StageMacroEdge("start", "regime_enter", None, 0., False, 1., .75, 6,
                           8, 6, ArrivalValue(6, 1., 1.))]
        b._default_demand = replace(b.plan_stage("start"), confidence=.9,
                                    utility=.8, source_stage=None)
        planner = SequenceSearchPlanner(horizon=1, step_stride=1, beam_width=2,
                                        value_weight=.1, stage_bridge=b)
        entry = np.array([.25, 0.], dtype=np.float32)
        target = np.array([.4, 1.])
        for _ in range(2):
            b.begin_episode(entry)
            self.assertFalse(b.factor_satisfied(entry[None])[0])
            self.assertEqual(b.demand.confidence, .75)
            self.assertEqual(b.demand.source_stage, "start")
            self.assertEqual(b.stage_bonus(target[None])[0], 0.)
            b.record_decision(entry, 1, {1: target})
            b.observe_step(entry, target, Signal(), False, action=1)
        with b.evaluation():
            b.begin_episode(entry)
            self.assertAlmostEqual(b.stage_bonus(target[None])[0], .9 * .8)
            plan = planner.plan(State(entry), World(), Value(), None, (0, 1), np.zeros(0))
            self.assertEqual((plan.components["local_action"], plan.first_action), (0, 1))
            self.assertEqual(b.factor_evidence(b.demand).support, 2)

    def test_only_actual_boundary_reselects_and_uses_its_after_state(self):
        b = graph()
        best, other = b._stage_edges["start"]
        b._stage_edges["jump_0"] = [replace(other, src_stage="jump_0")]
        b.begin_episode(np.zeros(2))
        initial = b.demand
        b.observe_step(np.zeros(2), np.array([.4, .4]), Signal(), False)
        self.assertIs(b.demand, initial)
        b.observe_step(np.array([.4, .4]), np.ones(2), Signal(), False)
        self.assertEqual(b._current_stage, best.dst_stage)
        self.assertIsNone(b.demand)
