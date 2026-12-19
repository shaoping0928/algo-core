"""A beam diagnostic may report forecasts only for paths that survived search."""
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, State


class _World:
    def __init__(self):
        self.widths = []

    def predict_batch(self, states, actions, histories):
        self.widths.append(len(actions))
        return np.column_stack((10 * states[:, 0] + actions, histories[:, 0]))

    def predict_signal_batch(self, states, actions, histories):
        terminal = (states[:, 0] == 1) & (actions == 7)
        return 10. * terminal, terminal.astype(float)


def _plan(planner, world, values, actions=(2, 7)):
    def predict(states):
        return states[:, 0] % 100 / 100., np.array([values.get(x, 0.) for x in states[:, 0]])

    return planner.plan(State([1., 0.]), world, SimpleNamespace(predict_batch=predict),
                        None, actions, np.array([5.]))


class BranchShadowTests(unittest.TestCase):
    def test_reorders_survivors_and_recovers_each_physical_frame(self):
        planner = SequenceSearchPlanner(horizon=5, max_horizon=5, fine_steps=1, step_stride=2,
                                        hop_steps=2, beam_width=3, risk_weight=0.,
                                        value_weight=1., value_aggregation="terminal")
        planner.record_shadow_path = planner.record_shadow_branches = True
        emitted = []
        planner.selected_path_sink = emitted.append
        world = _World()
        # 1722 leads at the intermediate prune. Its 1777 peer overtakes it later.
        values = {1722: 7., 1277: 5., 1777: 4., 177722: 8., 127722: 6., 172277: 4.}
        plan = _plan(planner, world, values)
        self.assertEqual(world.widths, [2, 4, 4, 6, 6])
        self.assertEqual(plan.actions, [7])
        self.assertEqual(len(plan.states), 1)
        self.assertEqual(len(plan.shadow_branches), 2)
        for path, word in zip(plan.shadow_branches, ((7, 7, 7, 2, 2), (2, 7, 7, 2, 2))):
            self.assertEqual(tuple(a for a, _, _ in path), word)
            code, previous = 1, 5
            for action, predicted, risk in path:
                code = 10 * code + action
                np.testing.assert_array_equal(predicted, [code, previous])
                self.assertFalse(predicted.flags.writeable)
                self.assertEqual(risk, code % 100 / 100.)
                previous = action
        self.assertEqual(plan.shadow_path, tuple((a, p) for a, _, p in plan.shadow_branches[0]))
        self.assertEqual(len(emitted), 1)
        emitted[0][0][1][0] = -1
        self.assertEqual(plan.shadow_branches[0][0][1][0], 17)
        self.assertEqual(plan.states[0].vector[0], 17)

    def test_winner_is_the_selected_survivor_even_if_its_sibling_ranks_higher(self):
        bridge = SimpleNamespace(demand=None, read_only=False, stage_bonus=lambda s: np.zeros(len(s)),
                                 record_decision=lambda *args: None)
        planner = SequenceSearchPlanner(horizon=2, step_stride=1, beam_width=4, risk_weight=0.,
                                        value_weight=1., value_aggregation="terminal", stage_bridge=bridge)
        planner.exploring = planner.record_shadow_branches = True
        planner.training_selector = lambda rank, first, best: np.flatnonzero(first == 7)[-1]
        plan = _plan(planner, _World(), {122: 4., 127: 3., 172: 2., 177: 1.})
        self.assertEqual(plan.first_action, 7)
        self.assertEqual([path[-1][1][0] for path in plan.shadow_branches], [177, 122])
        self.assertEqual(plan.shadow_path, ())

    def test_stage_recollection_can_rank_a_path_but_cannot_replace_its_prediction(self):
        demand = SimpleNamespace(stage_signal="exit")
        bridge = SimpleNamespace(demand=demand, read_only=True,
                                 stage_bonus=lambda s: (s[:, 0] == 99.).astype(float))
        query = SimpleNamespace(demand=demand,
                                stage_states=lambda s, a: np.where(a[:, None] == 7, 99., s))
        planner = SequenceSearchPlanner(horizon=1, step_stride=1, stage_bridge=bridge)
        planner.record_shadow_branches = True
        value = SimpleNamespace(predict_batch=lambda s: (np.zeros(len(s)), np.zeros(len(s))))
        root = State([1., 0.], info={"stage_query": query})
        plan = planner.plan(root, _World(), value, None, (2, 7), np.array([5.]))
        self.assertEqual(plan.components["local_action"], 2)
        self.assertEqual(plan.first_action, 7)
        self.assertEqual([path[0][1][0] for path in plan.shadow_branches], [17, 12])

    def test_no_reconstruction_of_pruned_actions_or_post_terminal_frames(self):
        planner = SequenceSearchPlanner(horizon=3, step_stride=1, beam_width=2, risk_weight=0.,
                                        value_weight=1., value_aggregation="path")
        planner.record_shadow_branches = True
        plan = _plan(planner, _World(), {12: 1.})
        self.assertEqual([(path[0][0], len(path)) for path in plan.shadow_branches],
                         [(7, 1), (2, 3)])
        # With more actions than slots there is no per-action reservation.
        # Both final survivors descend from 7, even though 2 passed the first prune.
        plan = _plan(planner, _World(), {12: 1.}, actions=(2, 7, 9))
        self.assertEqual([(path[0][0], len(path)) for path in plan.shadow_branches], [(7, 1)])

    def test_default_and_enabled_diagnostics_share_decisions_and_noise_draws(self):
        runs = []
        for path, branches in ((False, False), (True, False), (True, True)):
            planner = SequenceSearchPlanner(horizon=3, step_stride=1, noise_seed=91, decision_noise=2.)
            self.assertFalse(planner.record_shadow_branches)
            planner.record_shadow_path = path
            planner.record_shadow_branches = branches
            planner.exploring = True
            world = _World()
            plans = [_plan(planner, world, {}) for _ in range(5)]
            for plan in plans:
                self.assertEqual(bool(plan.shadow_path), path)
                self.assertEqual(bool(plan.shadow_branches), branches)
                if branches:
                    self.assertEqual(plan.first_action, plan.shadow_branches[0][0][0])
            runs.append((world.widths, planner.diagnostics(),
                         [(p.actions, tuple(p.states[0].vector), p.cost, p.components) for p in plans]))
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0], runs[2])
