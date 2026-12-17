"""Check path scoring on small beams whose individual edges are identifiable."""
import unittest
from types import SimpleNamespace

import numpy as np

from core.arch import (
    RidgeWorldModel, SequenceSearchPlanner, Signal, State, StateTransition,
)


class _Branches:
    """Each action appends a digit to the root 1. Edge labels use the arrival ID."""

    def __init__(self, rewards=None, done=None):
        self.rewards = rewards or {}
        self.done = done or {}
        self.histories = {}
        self.widths = []

    def predict_batch(self, states, actions, histories):
        self.widths.append(len(actions))
        return 10 * states + actions[:, None]

    def predict_signal_batch(self, states, actions, histories):
        ids = 10 * states[:, 0] + actions
        self.histories.update((k, tuple(h)) for k, h in zip(ids, histories))
        return (np.array([self.rewards.get(k, 0.) for k in ids]),
                np.array([self.done.get(k, 0.) for k in ids]))


class _Values:
    def __init__(self, values):
        self.values = values

    def predict_batch(self, states):
        return np.zeros(len(states)), np.array([self.values.get(k, 0.) for k in states[:, 0]])


def _plan(world, values, *, actions=(0, 1), depth=2, stride=1, **kwargs):
    planner = SequenceSearchPlanner(
        horizon=depth, max_horizon=depth, step_stride=stride, fine_steps=1,
        value_weight=1., max_history=2, beam_width=2, **kwargs,
    )
    return planner.plan(State([1]), world, _Values(values), None, actions, np.array([5, 6]))


class PathScoringTests(unittest.TestCase):
    def test_secondary_score_changes_only_exact_ties(self):
        world = _Branches({11: 5.})
        default = _plan(world, {})
        self.assertEqual(default.first_action, 0)
        self.assertFalse(world.histories)
        for order in ((0, 1), (1, 0)):
            tied = _plan(world, {}, actions=order, path_tie_break=True)
            self.assertEqual(tied.first_action, 1)
            self.assertEqual(tied.cost, default.cost)
            # A tiny but nonzero primary advantage still wins.
            values = {100: 1e-12}
            before = _plan(world, values, actions=order)
            after = _plan(world, values, actions=order, path_tie_break=True)
            self.assertEqual(after.first_action, 0)
            self.assertEqual(after.cost, before.cost)

    def test_unresolved_ties_do_not_depend_on_action_enumeration(self):
        planner = SequenceSearchPlanner(horizon=3, step_stride=1, beam_width=2,
                                        max_history=2, path_tie_break=True)
        choices = {planner.plan(State([1]), _Branches(), _Values({}), None, order, h).first_action
                   for order in ((0, 1), (1, 0))
                   for h in (None, [], [0., 0.], [0., 0., 9.])}
        self.assertEqual(len(choices), 1)

    def test_action_risk_without_explicit_ids_uses_callers_order(self):
        planner = SequenceSearchPlanner(horizon=1, step_stride=1, risk_action_weight=1.,
                                        path_tie_break=True)
        value = _Values({})
        value.predict_risk_actions = lambda states: np.array([[0., .5]])
        for order in ((0, 1), (1, 0)):
            plan = planner.plan(State([1]), _Branches(), value, None, order, None)
            self.assertEqual(plan.first_action, order[0])

    def test_early_stop_before_first_prune_still_uses_edge_tie_break(self):
        planner = SequenceSearchPlanner(horizon=1, max_horizon=3, step_stride=1,
                                        hop_steps=3, chunk_size=1, adaptive_margin=0.,
                                        path_tie_break=True)
        for best in (0, 1):
            world = _Branches({10 + best: 3.})
            plan = planner.plan(State([1]), world, _Values({}), None, (0, 1), None)
            self.assertEqual(world.widths, [2])
            self.assertEqual(plan.first_action, best)

    def test_stride_preserves_history_and_survival_across_beam_reordering(self):
        world = _Branches({11: 2., 111: 4., 1111: 8., 11110: 16., 111100: 32.},
                          {11: .25, 111: .5})
        # The intermediate beam ranks 000 ahead of 111. Only 11100 wins at the end.
        plan = _plan(world, {1000: 40., 1111: 1., 111100: 12.}, depth=5, stride=2,
                     value_gamma=.5, value_aggregation="path")
        self.assertEqual(plan.first_action, 1)
        self.assertEqual([world.histories[k] for k in (11, 111, 1111, 11110, 111100)],
                         [(5, 6), (1, 5), (1, 1), (1, 1), (0, 1)])
        prefix = 2 + .5 * .75 * 4 + .25 * .375 * 8 + .125 * .375 * 16
        # The arrival value already includes the last reward.
        self.assertAlmostEqual(plan.cost, -(prefix + .0625 * .375 * 12))
        self.assertAlmostEqual(plan.components["edge_return"], prefix + .0625 * .375 * 32)
        self.assertAlmostEqual(plan.components["survival"], .375)

    def test_certain_termination_stops_future_rewards_and_bootstrap(self):
        for depth in (1, 3):
            world = _Branches({10: 2., 100: 91., 1000: 92.}, {10: 1.})
            plan = _plan(world, {10: 20., 1000: 99.}, actions=(0,), depth=depth,
                         value_aggregation="path")
            self.assertEqual(plan.cost, -2.)
            self.assertEqual(plan.components["edge_return"], 2.)
            self.assertEqual(plan.components["survival"], 0.)

    def test_terminal_path_cannot_earn_later_stage_credit(self):
        bridge = SimpleNamespace(
            demand=SimpleNamespace(stage_signal="exit"), read_only=True,
            stage_bonus=lambda states: (states[:, 0] > 50).astype(float),
        )
        planner = SequenceSearchPlanner(horizon=3, step_stride=1, stage_bridge=bridge,
                                        value_aggregation="path", value_weight=1.)
        records = []
        planner.selected_path_sink = records.append
        plan = planner.plan(State([1]), _Branches({10: 2.}, {10: 1.}),
                            _Values({}), None, (0,), None)
        self.assertEqual(plan.components["stage_bonus"], 0.)
        self.assertEqual(len(records[0]), 1)
        self.assertEqual(records[0][0][1][0], 10)

    def test_stage_near_tie_logic_preserves_exact_tie_resolution(self):
        bridge = SimpleNamespace(
            demand=SimpleNamespace(stage_signal="exit"), read_only=True,
            stage_bonus=lambda states: np.ones(len(states)),
        )
        for mode in ("stage_veto", "stage_tie_break"):
            plan = _plan(_Branches({11: 3.}), {}, path_tie_break=True,
                         stage_bridge=bridge, **{mode: True})
            self.assertEqual(plan.first_action, 1)

    def test_reserve_expands_only_equal_cutoffs_with_a_shared_limit(self):
        values = {110: 2., 111: 2., 1000: 1., 1110: 9.}
        options = dict(depth=3, value_aggregation="terminal")
        self.assertEqual(_plan(_Branches(), values, **options).first_action, 0)
        world = _Branches()
        plan = _plan(world, values, beam_tie_reserve=1, **options)
        self.assertEqual(plan.first_action, 1)
        self.assertEqual(world.widths, [2, 4, 6])
        values.update({111: 1.9, 101: -1.})
        world = _Branches()
        self.assertEqual(_plan(world, values, beam_tie_reserve=1, **options).first_action, 0)
        self.assertEqual(world.widths, [2, 4, 4])

    def test_signal_head_uses_real_terminal_rows_even_when_dynamics_drop_them(self):
        world = RidgeWorldModel(1, (2, 7), outcomes=True, drop_terminal=True,
                                positive_weight=1., history_dim=1)
        rows = [StateTransition(State([1]), a, State([2]),
                                Signal(dopamine=r, done=end), episode=i,
                                history=np.array([3.]))
                for i, (a, r, end) in enumerate(((2, .5, False), (7, 4., True)))]
        world.fit(rows)
        reward, done = world.predict_signal_batch(
            np.ones((2, 1)), np.array([2, 7]), np.full((2, 1), 3.))
        np.testing.assert_allclose(reward, [.5, 4.], atol=.005)
        np.testing.assert_allclose(done, [0., 1.], atol=.005)
        for i, row in enumerate(rows):
            scalar = world.predict_signal(row.state, row.action, row.history)
            self.assertAlmostEqual(reward[i], scalar.dopamine)
            self.assertEqual(done[i] >= .5, scalar.done)
