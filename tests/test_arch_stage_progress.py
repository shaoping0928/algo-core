"""Separate the value of a stage, an approach forecast and control authority."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, Signal, StageBridge, State, build_search_system
from core.arch.stage_bridge import StageMacroEdge
from core.arch.stage_progress import ProgressForecast, approach
from core.arch.stage_values import ArrivalValue


def system(mode="validated"):
    bridge = StageBridge(value_mode=mode, reward_mode="first")
    bridge._obs_dim = bridge._ext_dim = 1
    bridge._medians = np.zeros(1)
    bridge._jump_thresholds = np.array([.95])
    bridge.admitted = {"jump_0": 1.}
    bridge._stage_edges = {"start": [StageMacroEdge(
        "start", "jump_0", 0, 1., True, 0., .8, 8, 10, 8,
        ArrivalValue(8, 5., 4., survival=4., safe_support=8, failed_support=2))]}
    return bridge


def verify_arrivals(b):
    for _ in range(2):
        b.begin_episode(np.zeros(1))
        b.record_decision(np.zeros(1), 1, {1: np.array([1.1])})
        b.observe_step(np.zeros(1), np.array([1.1]), Signal(), False, action=1)
        b.observe_step(np.array([1.1]), np.zeros(1), Signal(done=True), True)
    b.begin_episode(np.zeros(1))


def experience(b, *, good=True):
    """Two different executed actions in the same route. One episode vote."""
    b.begin_episode(np.zeros(1))
    for a, x, y in [(0, 0., .1), (1, .1, .8)]:
        f = ProgressForecast(b.return_key(), b.demand, a, 0., .5, 1,
                             np.array([1. - x]), (y - x) / (1. - x), "approach")
        b.record_decision(np.array([x]), a, {a: np.array([y])}, hit_steps={}, progress=f)
        b.observe_step(np.array([x]), np.array([y]), Signal(dopamine=3. * (a == good)),
                       False, action=a)
    b.observe_step(np.array([.8]), np.array([.8]), Signal(done=True), True, action=0)


class World:
    def predict_batch(self, states, actions, histories):
        return np.where(actions[:, None], .8, .1)


class Value:
    def __init__(self, risk=0.):
        self.risk = risk

    def predict_batch(self, states):
        return self.risk * states[:, 0], -.001 * states[:, 0]


def plan(b, *, world=None, value=None, horizon=1, **kwargs):
    planner = SequenceSearchPlanner(horizon=horizon, gamma=.5, step_stride=1, beam_width=8,
                                    stage_bridge=b, **kwargs)
    return planner.plan(State(np.zeros(1)), world or World(), value or Value(), None,
                        (0, 1), np.empty(0))


class StagePriceTests(unittest.TestCase):
    def test_unknown_or_unwired_mode_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "stage_value_mode"):
            build_search_system(None, stage_value_mode="typo")
        with self.assertRaisesRegex(ValueError, "stage search"):
            build_search_system(None, stage_search=False, stage_value_mode="split")

    def test_return_loop_does_not_sell_survival_twice_but_keeps_exit_contrast(self):
        b = system("split")
        edge = b._stage_edges["start"][0]
        loop = replace(edge, src_stage="jump_0", dst_stage="start")
        b._continuations = {"jump_0": [loop]}
        self.assertAlmostEqual(b.plan_stage("start").utility, 1.)
        for support in (1, 3):
            price = replace(edge.arrival, advantage=6., within_safe=2.,
                            alternative_support=support, safe_support=8 + support)
            b._continuations["jump_0"] = [replace(loop, arrival=price)]
            extra = .95 * .8 * .25 * 2. if support == 3 else 0.
            self.assertAlmostEqual(b.plan_stage("start").utility, 1. + extra)
        b._default_demand = replace(b.plan_stage("start"), pooled_survival=3., confidence=.7)
        b._boundary_goals["jump_0"] = (0, True, 1., False)
        self.assertAlmostEqual(b.plan_stage("start").utility, .25 * 3. * .7 / .8 + extra)

    def test_no_first_hit_race_and_a_near_miss_never_consumes_a_hit(self):
        class Cross:
            def predict_batch(self, states, actions, histories):
                return np.where(states == 0, np.where(actions[:, None], 1., .5), 1.)

        b = system()
        verify_arrivals(b)
        p = plan(b, world=Cross(), horizon=2)
        self.assertTrue(p.components["stage_bonus"] > 0.)
        self.assertEqual(p.first_action, 0)
        self.assertEqual(b._hit_step, 2)

        class NearMiss:
            def predict_batch(self, states, actions, histories):
                return np.where(states == 0, np.where(actions[:, None], .1, .9),
                                np.where(states > .5, .3, 1.))

        p = plan(b, world=NearMiss(), horizon=2)
        self.assertEqual(p.first_action, 1)
        self.assertEqual(b._hit_step, 2)
        self.assertEqual(p.components["stage_progress_change"], 0)


class StageProgressTests(unittest.TestCase):
    def test_progress_is_relative_per_member_and_revoked_when_a_guard_is_lost(self):
        start = np.array([10., .01, 0.])
        now = np.array([[2., .005, 0.], [2., 0., .1], [12., 0., 0.]])
        np.testing.assert_allclose(approach(start, now), [.5, 0., 0.])

    def test_real_residual_and_permission_are_both_required_and_not_transition_credit(self):
        b = system()
        verify_arrivals(b)
        for _ in range(3):
            experience(b)
        b.begin_episode(np.zeros(1))
        key = b.return_key()
        evidence = b.progress.evidence[key, 1, .5]
        self.assertEqual(evidence.realized.count, 3)
        self.assertEqual(evidence.residual.mean, 1.5)
        self.assertEqual(evidence.net.mean, 1.5)
        before = b.factor_evidence(b.demand)
        self.assertEqual(before.support, 2)
        self.assertEqual(plan(b).first_action, 0)
        b.progress.control = True
        p = plan(b)
        self.assertEqual((p.components["local_action"], p.first_action), (0, 1))
        self.assertEqual(p.components["stage_progress_change"], 1)
        self.assertAlmostEqual(p.components["stage_progress"], .8)
        self.assertEqual(p.components["stage_bonus"], 0.)
        self.assertEqual(b._last_trace.wired, ())
        self.assertIsNone(b._hit_step)
        saved = b.progress.pending
        with b.evaluation():
            b.begin_episode(np.zeros(1))
            self.assertEqual(plan(b).first_action, 1)
            b.observe_step(np.zeros(1), np.array([.8]), Signal(done=True), True)
        self.assertIs(b.progress.pending, saved)
        b.observe_step(np.zeros(1), np.array([.8]), Signal(done=True), True, action=1)
        self.assertEqual(b.factor_evidence(b.demand), before)
        self.assertEqual(evidence.realized.count, 3)
        b.begin_episode(np.zeros(1))
        self.assertEqual(plan(b, stage_bonus_weight=0.).first_action, 0)
        self.assertEqual(plan(b, risk_weight=0., value=Value(.1)).first_action, 0)
        b._jump_thresholds[0] += .01
        self.assertEqual(plan(b).first_action, 0)

    def test_partial_or_unexecuted_plans_do_not_settle_and_negative_evidence_withdraws(self):
        b = system()
        verify_arrivals(b)
        plan(b)
        b.observe_step(np.zeros(1), np.array([.1]), Signal(), False, action=0)
        b.begin_episode(np.zeros(1))
        self.assertEqual(b.progress.censored, 1)
        plan(b)
        b.observe_step(np.zeros(1), np.array([.8]), Signal(), True, action=1)
        self.assertFalse(b.progress.outcomes)
        for _ in range(3):
            experience(b)
        experience(b, good=False)
        b.begin_episode(np.zeros(1))
        b.progress.control = True
        self.assertEqual(plan(b).components["stage_progress_weight"], 0.)

    def test_competing_crossing_disables_partial_score(self):
        b = system()
        b._jump_thresholds[0] = .6
        verify_arrivals(b)
        for _ in range(3):
            experience(b)
        b.begin_episode(np.zeros(1))
        b.progress.control = True
        self.assertEqual(plan(b).first_action, 0)
        self.assertGreater(b.progress.outcomes["approach", "closed"]["count"], 0)

    def test_closing_observation_cannot_retroactively_supply_a_pre_exit_condition(self):
        b = system()
        b.begin_episode(np.zeros(1))
        for pre_exit, cut, pain, expected in (
            (True, "jump_0", 0., "closed"),
            (False, "other", 0., "closed"),
            (False, "jump_0", 1., "closed"),
            (False, "jump_0", 0., "hit"),
        ):
            b.demand = replace(b.demand, pre_exit=pre_exit)
            b.progress.pending = ProgressForecast(
                b.return_key(), b.demand, 1, 3., .5, 1, np.ones(1), .7, "approach")
            n = b.progress.outcomes["approach", expected]["count"]
            b.progress.observe(b, 1, np.array([1.1]), Signal(2., pain), cut, False)
            b.progress.observe(b, 0, np.zeros(1), Signal(done=True), None, True)
            self.assertEqual(b.progress.outcomes["approach", expected]["count"], n + 1)
        # The first-child prediction includes the incoming reward, never pain.
        closed = b.progress.outcomes["approach", "closed"]
        self.assertEqual((closed["residual"], closed["net"]), (-3., 5.))

    def test_hold_requires_followup_and_stops_on_loss(self):
        b = system()
        b.begin_episode(np.zeros(1))
        for endpoint, expected in [(1., "held"), (.8, "hit")]:
            b.progress.pending = ProgressForecast(
                b.return_key(), b.demand, 1, 2., .5, 2, np.ones(1), .7, "approach")
            b.progress.observe(b, 1, np.array([1.1]), Signal(1.), "jump_0", False)
            b.progress.observe(b, 0, np.array([endpoint]), Signal(4.), None, False)
            b.progress.observe(b, 0, np.zeros(1), Signal(done=True), None, True)
            self.assertEqual(b.progress.outcomes["approach", expected]["residual"], 1.)

    def test_terminal_reset_cannot_complete_a_hit_or_confirm_a_hold(self):
        for horizon, expected in ((1, "closed"), (2, "hit")):
            b = system()
            b.begin_episode(np.zeros(1))
            b.progress.pending = ProgressForecast(
                b.return_key(), b.demand, 1, 2., .5, horizon, np.ones(1), .7, "approach")
            if horizon == 2:
                b.progress.observe(b, 1, np.array([1.1]), Signal(1.), "jump_0", False)
            b.progress.observe(b, 1, np.array([1.1]), Signal(4., done=True), "jump_0", True)
            self.assertEqual(b.progress.outcomes["approach", expected]["count"], 1)
