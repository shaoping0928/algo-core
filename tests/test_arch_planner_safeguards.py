"""Stage guidance must preserve risk guards and credit the executed path."""
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, Signal, State
from core.arch.boundary_rules import BoundaryLiteral
from core.arch.stage_progress import StageProgress
from core.arch.stage_wire import WiredPlanner


class PlannerSafeguards(unittest.TestCase):
    def choice(self, mode, *, pain=0., guard=.05, weight=1., q=0.):
        world = SimpleNamespace(predict_batch=lambda s, a, h: a[:, None].astype(float))
        value = SimpleNamespace(
            predict_batch=lambda s: (pain * s[:, 0], -.01 * s[:, 0]),
            predict_risk_actions=lambda s: np.array([[0., q]]))
        bridge = SimpleNamespace(
            demand=SimpleNamespace(stage_signal="next", utility=1.),
            stage_bonus=lambda s: s[:, 0], read_only=True)
        p = SequenceSearchPlanner(horizon=1, step_stride=1, risk_weight=.01,
                                  value_weight=1., stage_bridge=bridge,
                                  stage_risk_guard=guard, stage_bonus_weight=weight,
                                  risk_action_weight=1., **({mode: True} if mode else {}))
        return p.plan(State([0.]), world, value, None, (0, 1), np.empty(0)).first_action

    def test_filtered_hits_cannot_be_reinstated_by_final_reranking(self):
        for mode in (None, "stage_veto", "stage_tie_break"):
            with self.subTest(mode=mode):
                self.assertEqual(self.choice(mode, pain=1., guard=0.), 0)
                self.assertEqual(self.choice(mode, pain=.2), 0)
                self.assertEqual(self.choice(mode, weight=0.), 0)
                self.assertEqual(self.choice(mode, pain=.01), 1)

    def test_action_risk_and_stable_tie_order_are_preserved(self):
        for mode in ("stage_veto", "stage_tie_break"):
            self.assertEqual(self.choice(mode, q=.01), 0)
        p = SequenceSearchPlanner(stage_tie_break=True)
        self.assertEqual(p._tie_break_choice(np.zeros(2), np.array([0., 1.]),
                                             np.array([1, 0]), (1, 0)), 0)

    def test_wiring_resets_inner_cooldown(self):
        p = SequenceSearchPlanner()
        p._stage_cooldown_left = 9
        WiredPlanner(p, None).begin_episode()
        self.assertEqual(p._stage_cooldown_left, 0)

    def coupled(self, *, weight, threshold=-1.5, q=0., hit=False):
        progress = StageProgress()
        progress.control = True
        progress.price = lambda *args: 1.

        def record(root, action, paths, **data):
            progress.pending = data["progress"]

        target = 1. if hit else 2.
        bridge = SimpleNamespace(
            demand=SimpleNamespace(stage_signal="next", utility=1., threshold=target,
                                   condition=None, above=True, pre_exit=False),
            progress=progress, value_mode="validated", reward_mode="first",
            return_key=lambda: ("route",), demand_price=lambda: 1., min_support=2,
            factor_values=lambda s, demand: s[:, 0],
            predicted_crossings=lambda x, y, t: (np.zeros(len(x), bool), None),
            factor_satisfied=lambda s: s[:, 0] >= target,
            stage_bonus=lambda s: (s[:, 0] >= target).astype(float),
            read_only=False, record_decision=record)
        p = SequenceSearchPlanner(horizon=1, step_stride=1, value_weight=1.,
                                  stage_bridge=bridge, stage_bonus_weight=1., risk_action_weight=1.)
        literal = BoundaryLiteral(0, False, "<", threshold)
        p.continuation_demands = (("stage", 1, weight, [(0, 1., literal, 0., 0.)]),)
        world = SimpleNamespace(predict_batch=lambda s, a, h: 2. * a[:, None] - 1.)
        value = SimpleNamespace(
            predict_batch=lambda s: (np.zeros(len(s)), -.01 * s[:, 0]),
            predict_risk_actions=lambda s: np.array([[0., q]]))
        plan = p.plan(State([0.]), world, value, None, (0, 1), np.empty(0))
        return plan, bridge

    def test_both_forecasts_recorded_with_only_one_effective_price(self):
        for weight, chosen, cost in ((.1, 1, .01), (.001, 0, -.009)):
            plan, bridge = self.coupled(weight=weight)
            self.assertEqual(plan.first_action, chosen)
            self.assertAlmostEqual(plan.cost, cost)
            self.assertEqual(plan.components["continuation_applied"], 1)
            self.assertEqual(plan.components["continuation_change"], chosen)
            self.assertEqual(plan.components["stage_progress_change"], 0)
            self.assertEqual(plan.components["stage_progress"], .5 * chosen)
            self.assertEqual(bridge.progress.pending.action, chosen)
            bridge.progress.observe(bridge, 1 - chosen, np.ones(1), Signal(), None, True)
            self.assertFalse(bridge.progress.outcomes)

    def test_inactive_displacement_does_not_suppress_validated_progress(self):
        plan, bridge = self.coupled(weight=1., threshold=-3.)
        self.assertEqual(plan.first_action, 1)
        self.assertEqual(plan.components["continuation_applied"], 0)
        self.assertEqual(plan.components["stage_progress_change"], 1)
        self.assertAlmostEqual(plan.cost, -.49)
        bridge.progress.observe(bridge, 1, np.ones(1), Signal(), None, False)
        bridge.progress.observe(bridge, 0, np.ones(1), Signal(), None, True)
        self.assertEqual(bridge.progress.outcomes["approach", "closer"]["count"], 1)

    def test_neither_route_can_buy_an_increase_in_first_action_risk(self):
        plan, _ = self.coupled(weight=1., q=.01)
        self.assertEqual(plan.first_action, 0)
        self.assertEqual(plan.components["continuation_applied"], 0)
        self.assertEqual(plan.components["stage_progress_change"], 0)

    def test_hit_precedes_both_partial_estimates(self):
        plan, _ = self.coupled(weight=1., hit=True)
        self.assertEqual(plan.first_action, 1)
        self.assertEqual(plan.components["continuation_applied"], 0)
        self.assertEqual(plan.components["stage_progress_change"], 0)
        self.assertAlmostEqual(plan.cost, -.99)
