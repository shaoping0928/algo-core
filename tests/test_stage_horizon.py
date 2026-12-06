import unittest

import numpy as np

from core.arch import EdgeBank, SystemConfig, build_reference_system
from core.arch.stage_feedback import FactorBelief, StageBelief, WiringBelief
from core.arch.stage_horizon import (
    Choice,
    LayerSpec,
    compare_policies,
    demand_from_windows,
    forecast_accuracy,
    roll,
    separating_instant,
)
from core.arch.toy import LineWalk


ALIGN, NOISE = 1, 2
INSTANTS = (ALIGN, NOISE)
CROSSING = 5


def window(kind):
    aligns = (1.0, 1.0, 1.0, 0.0) if kind == "cross" else (0.0, 0.0, 0.0, 0.0)
    noises = (0.0, 1.0, 0.0, 1.0)
    return tuple(zip(aligns, noises))


def split(count=8):
    kinds = tuple(kind for kind in ("cross", "fail") for _ in range(count))
    windows = tuple(window(kind) for kind in kinds)
    targets = kinds
    return windows, targets


def choices(include_factor):
    late = (ALIGN,) if include_factor else (NOISE,)
    reward = 1.0 if include_factor else 0.0
    return (
        Choice(0, 1.0, 0.8, (NOISE,), 0.0),
        Choice(1, 0.2, 0.3, late, reward),
    )


def episode():
    return tuple(choices(index == 2) for index in range(4))


class StageHorizonTests(unittest.TestCase):
    def test_a_longer_window_predicts_what_the_latest_step_cannot(self):
        train, train_targets = split()
        holdout, holdout_targets = split()
        short = forecast_accuracy(train, train_targets, holdout, holdout_targets, 1)
        coarse = forecast_accuracy(train, train_targets, holdout, holdout_targets, 4)
        self.assertEqual(coarse, 1.0)
        self.assertEqual(short, 0.5)
        self.assertGreater(coarse, short)
        self.assertEqual(
            separating_instant(train, train_targets, INSTANTS, 4), ALIGN,
        )
        self.assertIsNone(separating_instant(train, train_targets, INSTANTS, 1))

    def test_the_upper_demand_changes_only_the_later_replan_that_can_meet_it(self):
        train, targets = split(2)
        held = WiringBelief()
        long_demand = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(1, 4, 4), CROSSING, 1.0,
        )
        short_demand = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(0, 1, 4), CROSSING, 1.0,
        )
        self.assertIsNotNone(long_demand)
        self.assertEqual(long_demand.factor_ids, (ALIGN,))
        self.assertIsNone(short_demand)
        outcome = roll(episode(), long_demand, held, "demand")
        local = roll(episode(), long_demand, held, "local")
        self.assertEqual(outcome.actions, (0, 0, 1, 0))
        self.assertEqual(outcome.reranked, (False, False, True, False))
        self.assertEqual(outcome.native_return, 1.0)
        self.assertEqual(local.actions, (0, 0, 0, 0))
        self.assertEqual(local.native_return, 0.0)

    def test_a_short_budget_expires_before_the_factor_is_available(self):
        train, targets = split(2)
        early = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(1, 4, 2), CROSSING, 1.0,
        )
        outcome = roll(episode(), early, WiringBelief(), "demand")
        self.assertEqual(outcome.actions, (0, 0, 0, 0))
        self.assertEqual(outcome.reranked, (False, False, False, False))
        self.assertEqual(outcome.native_return, 0.0)

    def test_negative_feedback_withdraws_the_demand(self):
        train, targets = split(2)
        demand = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(1, 4, 4), CROSSING, 1.0,
        )
        withdrawn = WiringBelief(
            (StageBelief(CROSSING, 0.0, 1),),
            (FactorBelief(CROSSING, ALIGN, 3, 3, 0, -0.2),),
        )
        outcome = roll(episode(), demand, withdrawn, "demand")
        self.assertEqual(outcome.actions, (0, 0, 0, 0))
        self.assertFalse(any(outcome.reranked))

    def test_unseen_episodes_keep_the_return_gain_under_one_budget(self):
        train, targets = split()
        demand = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(1, 4, 4), CROSSING, 1.0,
        )
        holdout = tuple(episode() for _ in range(8))
        report = compare_policies(holdout, demand, WiringBelief())
        self.assertEqual(report.local_return, 0.0)
        self.assertEqual(report.lookahead_return, 0.0)
        self.assertEqual(report.demand_return, 1.0)
        self.assertEqual(report.local_reached, 0.0)
        self.assertEqual(report.lookahead_reached, 0.0)
        self.assertEqual(report.demand_reached, 1.0)
        missed = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(0, 1, 4), CROSSING, 1.0,
        )
        short = compare_policies(holdout, missed, WiringBelief())
        self.assertEqual(short.demand_return, short.local_return)

    def test_horizon_replay_does_not_write_the_bank_or_the_planner(self):
        bank = EdgeBank()
        bank.observe_transition(ALIGN, NOISE, action=1)
        before = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        train, targets = split(2)
        demand = demand_from_windows(
            train, targets, INSTANTS, LayerSpec(1, 4, 4), CROSSING, 1.0,
        )
        compare_policies((episode(), episode()), demand)
        after = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        self.assertEqual(before, after)

        system = build_reference_system(LineWalk, SystemConfig(seed=0, horizon=2))
        state = system.state(np.eye(5)[1], np.zeros(0))
        history = np.zeros(0)

        def planned():
            plan = system.planner.plan(
                state, system.world, system.value, system.objective,
                system.action_space, history,
            )
            return plan.first_action, float(plan.cost)

        first = planned()
        compare_policies((episode(),), demand)
        self.assertEqual(planned(), first)


if __name__ == "__main__":
    unittest.main()
