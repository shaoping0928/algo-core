"""Behavioral checks from observation-only discovery to committed credit."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, Signal, StageBridge, State, Transition
from core.arch.concepts import ConceptGraph
from core.arch.conditional_transition import ConditionalTransition, observable_concepts
from core.arch.stage_dynamics import exit_conditions
from core.arch.stage_feedback import FactorBelief
from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory
from core.arch.stage_values import ArrivalValue


def xor_bridge(order, reward_xor):
    graph = ConceptGraph()
    zero = graph.add("const", value=0.)
    x, y = (graph.add("gt", graph.add("input", value=order.index(i)), zero) for i in (0, 1))
    graph.roots = [graph.add("xor", x, y)]
    rows = []
    for ep in range(40):
        first, second = ep % 2, (ep // 2) % 2
        obs = np.zeros(4)
        for step in range(8):
            action = (first, second)[step % 2]
            nxt = obs.copy()
            nxt[step % 2] += .1 if action else -.1
            if step == 6:
                nxt[2 if first != second else 3] = 5.
            signal = Signal(dopamine=float((first != second) == reward_xor), done=step == 7)
            rows.append(Transition(obs[order], action, nxt[order], signal, ep, step))
            obs = nxt
    b = StageBridge()
    b.fit(rows, concepts=graph)
    return b


def learn_pair(reverse=False):
    episodes = []
    for i in range(40):
        x, y = i % 2, (i // 2) % 2
        hit = bool(x and y) ^ (reverse and i >= 28)
        episodes.append(Trajectory((StageStep(((0, x), (1, y)),
                                             ("jump_0" if hit else "other",)),)))
    memory = build_passage_memory(episodes, {"jump_0": 1., "other": 1.}, (0, 1))
    return exit_conditions(memory.segments, episodes, 2, set(), 3)


def bridge_for(rule):
    b = StageBridge()
    b._obs_dim = b._ext_dim = b._condition_width = 2
    b._jump_thresholds = np.array([1.5, 1.5])
    b.admitted = {"jump_0": 1., "jump_1": 1.}
    b.transition_counts = {"start": {"jump_0": 10, "other": 30}}
    b.exit_conditions = {("start", "jump_0"): rule}
    rows = [("start", "jump_0", (), True, 0.)] * 10 + [("start", "other", (), False, 0.)] * 30
    b._build_stage_edges(rows, np.zeros(2), set(), conditions=b.exit_conditions,
                         arrivals={("start", "jump_0"): ArrivalValue(10, 4., 2.)})
    b.begin_episode()
    return b


def credited(rule):
    b = bridge_for(rule)
    b.belief = b.belief.replace_factors(tuple(
        FactorBelief(b.demand.stage_id, col, 3, 3, 3, 1.) for col in rule.members))
    return b


class UnifiedTransitionTests(unittest.TestCase):
    def test_pair_requires_replication_and_simultaneous_match(self):
        rule = learn_pair()["start", "jump_0"]
        self.assertNotIn(("start", "jump_0"), learn_pair(reverse=True))
        self.assertEqual(rule.members, (0, 1))
        b = bridge_for(rule)
        self.assertEqual(b.exit_distribution("start")["jump_0"], .25)
        self.assertGreater(b.exit_distribution("start", [1, 1])["jump_0"],
                           b.exit_distribution("start", [1, 0])["jump_0"])
        for start, required in (([1., 0.], [1]), ([0., 0.], [0, 1])):
            b.begin_episode()
            x, y = np.array(start), np.ones(2)
            b.record_decision(x, 1, {0: np.array([0., 1.]), 1: y})
            self.assertEqual([(w.action, w.factor_id) for w in b._last_trace.wired],
                             [(1, i) for i in required])
            b.observe_step(x, y, Signal(), False, action=1)
            b.observe_step(y, np.array([3., 1.]), Signal(), False)
            self.assertEqual(b.last_settlement["required"], required)
            self.assertEqual(b.last_settlement["reason"], "commit")
        b.begin_episode()
        key = b.return_key()
        self.assertEqual({f.factor_id: f.support for f in b._route_beliefs[key].factors},
                         {0: 1, 1: 2})
        other = replace(rule, extra=((1, True, False, .8),))
        self.assertNotEqual(b.return_key(replace(b.demand, condition=other)), key)

    def test_rate_contrast_scales_value_once(self):
        for present, absent in ((.99, .01), (.51, .49)):
            b = credited(ConditionalTransition(0, True, False, .5, present, absent, .01, 20))
            self.assertAlmostEqual(b.demand.confidence, present)
            self.assertAlmostEqual(b.stage_bonus(np.ones((1, 2)))[0], .25 * 2 * (present - absent))

    def test_only_available_concepts_can_be_imported(self):
        g = ConceptGraph()
        x, y, history = (g.add("input", value=i) for i in range(3))
        test = g.add("gt", x, y)
        g.roots = [g.add("and", test, g.add("action", value=1)), g.add("sub", x, history), test]
        self.assertIsNone(observable_concepts(g, 2, blocked={0, 1}))
        view = observable_concepts(g, 2)
        self.assertEqual(view.roots, [test])
        b = bridge_for(ConditionalTransition(0, True, False, .5, 1., 0., .01, 20))
        b._shared = view
        b.demand = replace(b.demand, factor_id=2, condition=replace(b.demand.condition, column=2))
        np.testing.assert_array_equal(b.factor_satisfied(np.eye(2)), [True, False])
        key = b.return_key()
        g.roots = [g.add("lt", x, y)]
        b._shared = observable_concepts(g, 2)
        self.assertNotEqual(key, b.return_key())

    def test_beam_revokes_lost_or_wrong_exit_and_freezes_correct_crossing(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return np.where((states[:, 0] == 0)[:, None], np.ones_like(states), end)

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), np.zeros(len(states))

        b = credited(learn_pair()["start", "jump_0"])
        planner = SequenceSearchPlanner(horizon=2, step_stride=1, stage_bridge=b)
        for end, bonus in (([1., 0.], 0.), ([1., 3.], 0.), ([3., 0.], .5), ([1., 1.], .5)):
            b.begin_episode()
            plan = planner.plan(State([0., 0.]), World(), Value(), None, (0, 1), np.zeros(0))
            self.assertAlmostEqual(plan.components["stage_bonus"], bonus)
            self.assertEqual(bool(b._last_trace.wired), bool(bonus))
            self.assertEqual(b._current_stage, "start")

    def test_expired_bonus_cannot_change_action_through_pruning(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return np.where((states[:, 1] == 0)[:, None],
                                np.column_stack((actions, np.ones(len(actions)))),
                                np.zeros_like(states))

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), -.01 * states[:, 0]

        b = credited(learn_pair()["start", "jump_0"])
        planner = SequenceSearchPlanner(horizon=2, step_stride=1, beam_width=1,
                                        stage_bonus_weight=1., stage_bridge=b)
        paths = []
        planner.selected_path_sink = paths.append
        plan = planner.plan(State([0., 0.]), World(), Value(), None, (0, 1), np.zeros(0))
        self.assertEqual(plan.first_action, 0)
        self.assertEqual((b._last_action, planner.stage_changes, len(paths)), (0, 0, 1))

    def test_frame_xor_reused_after_permutation_and_reward_reversal(self):
        for order in ([0, 1, 2, 3], [1, 3, 0, 2]):
            prefer_same, prefer_diff = (xor_bridge(order, r) for r in (False, True))
            self.assertEqual(prefer_same.exit_conditions, prefer_diff.exit_conditions)
            sample = np.array([[.2, -.2, 0., 0.], [.2, .2, 0., 0.]])[:, order]
            for b, dest, mask in ((prefer_same, 3, [False, True]), (prefer_diff, 2, [True, False])):
                b.begin_episode()
                self.assertEqual(b.demand.stage_signal, f"jump_{order.index(dest)}")
                self.assertEqual(b.demand.factor_id, 4)
                self.assertGreater(b.demand.utility, 0.)
                np.testing.assert_array_equal(b.factor_satisfied(sample), mask)
                self.assertEqual(b.exit_distribution("start", sample[0])[b.demand.stage_signal],
                                 float(mask[0]))
