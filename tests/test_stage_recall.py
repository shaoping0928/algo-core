from dataclasses import replace
import pickle
import unittest

import numpy as np

from core.arch import (PointerSearchConfig, Signal, StageRecallConfig, State,
                       SystemConfig, Transition, build_search_system)
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import ActiveStageDemand, StageBridge
from core.arch.stage_demand import StageLedger
from core.arch.stage_feedback import FactorBelief, StageBelief, WiringBelief
from core.arch.stage_recall import StageRecall
from core.arch.sequence_planner import SequenceSearchPlanner


def commit(tree, ep, step, x, action, y, cut=None, terminal=False):
    tree.append(Transition(np.array([x]), action, np.array([y]), Signal(done=terminal),
                           ep, step), cut=cut)


def prefix(ep, window=0):
    tree = ExperienceTree(frame_window=window)
    commit(tree, ep, 0, 0., 1, 1., cut="other")
    commit(tree, ep, 1, 1., 0, 0.)
    return tree


def demand():
    return ActiveStageDemand(10, "target", 0, .5, True, 3., .9, StageLedger((), (), ()))


def train():
    recall = StageRecall(StageRecallConfig(), 1, StageBridge())
    for ep in range(3):
        tree = prefix(ep)
        q = recall.prepare(tree, ep, State([0]), demand())
        q.begin(1, [0.])
        commit(tree, ep, 2, 0., 1, 1.)
        q.settle(tree.frames[-1])
    return recall


class IdentityWorld:
    history_dim = 0

    def predict_batch(self, states, actions, histories):
        return states.copy()


class FlatValue:
    def predict_batch(self, states):
        return np.zeros(len(states)), np.zeros(len(states))


class Stream:
    action_space = (0, 1)
    obs_dim = 1

    def __init__(self, seed):
        self.reset()

    def reset(self):
        self.step_id = 0
        return np.array([0.])

    def step(self, action):
        self.step_id += 1
        done = self.step_id == 3
        return np.array([float(self.step_id % 2)]), Signal(done=done), done


class StageRecallTests(unittest.TestCase):
    def test_level_snapshot_preserves_prefix_and_uses_absolute_addresses(self):
        tree = ExperienceTree(frame_window=1)
        commit(tree, 3, 0, 4., 0, 1., terminal=True)
        self.assertIsNone(tree.latest(8))
        commit(tree, 8, 0, 1., 0, 2., cut="x")
        before = tree.latest(8)
        self.assertEqual(before.passage.end, "cut")
        commit(tree, 8, 1, 2., 0, 6.)
        commit(tree, 8, 2, 6., 0, 9.)
        current = tree.latest(8)
        self.assertEqual(current.previous, before.passage)
        self.assertEqual(before.whole.mean, (1.,))
        self.assertEqual(current.whole.mean, (3.,))
        self.assertEqual(current.passage.mean, (4.,))
        self.assertEqual(current.frame.motion, (3.,))
        self.assertEqual(list(current.addresses(9)), [2, 3])
        self.assertEqual(list(current.addresses(2, include_previous=True)), [2, 3])
        self.assertEqual(list(before.addresses(9, include_previous=True)), [1])
        tree.truncate()
        self.assertIsNone(StageRecall(StageRecallConfig(), 1, StageBridge()).prepare(
            tree, 8, State([9.]), demand()))

    def test_no_future_content_and_no_simulated_credit(self):
        recall = train()
        tree = prefix(6, window=1)
        state = State([0.])
        self.assertIsNone(recall.prepare(tree, 6, state, None))
        self.assertIn("experience_view", state.info)
        q = recall.prepare(tree, 6, state, demand())
        self.assertIsNone(q.focus)
        saved = pickle.dumps(recall)
        commit(tree, 6, 2, 0., 1, 9.)
        with self.assertRaises(ValueError):
            q.begin(1, [0.])
        # Even late expansion of a frozen prefix cannot see the new frame.
        x = np.zeros((2, 1))
        np.testing.assert_equal(q.stage_states(x, [0, 1]), [[0.], [1.]])
        self.assertEqual(q.trace, {1: (0,)})
        np.testing.assert_equal(x, 0.)
        self.assertEqual(saved, pickle.dumps(recall))
        recall.prepare(tree, 6, state, None)
        self.assertNotIn("stage_query", state.info)

    def test_condition_transfer_without_exact_observation_and_frozen_demand(self):
        bridge = StageBridge()
        for target in ("observation", "condition"):
            recall = StageRecall(StageRecallConfig(target=target), 1, bridge)
            for ep in range(4):
                tree = ExperienceTree()
                commit(tree, ep, 0, .01 * ep, 1, .61 + .01 * ep)
                commit(tree, ep, 1, .61 + .01 * ep, 0, .2)
                bridge.demand = demand()
                q = recall.prepare(tree, ep, State([.2]), bridge.demand)
                q.stage_states(np.zeros((1, 1)), [1])
                q.begin(1, [.2])
                bridge.demand = replace(bridge.demand, above=False)
                commit(tree, ep, 2, .2, 1, .91)
                q.settle(tree.frames[-1])
                self.assertEqual(q.audit["visible"], target == "condition")
                self.assertEqual(bool(q.trace), target == "condition" and ep == 3)
                self.assertEqual(q.audit["correct"], bool(q.trace))

    def test_budget_overflow_abstains_even_with_verified_rules(self):
        recall = train()
        recall.rules.config = replace(recall.rules.config, max_nodes=1)
        q = recall.prepare(prefix(7), 7, State([0.]), demand())
        np.testing.assert_equal(q.stage_states(np.zeros((1, 1)), [1]), 0.)
        self.assertFalse(q.trace)

    def test_budget_action_and_confirmation(self):
        recall = StageRecall(StageRecallConfig(), 1, StageBridge())
        for i in range(3):
            t = prefix(i)
            q = recall.prepare(t, i, State([0]), demand())
            np.testing.assert_equal(q.stage_states(np.zeros((1, 1)), [1]), 0.)
            q.begin(1, [0.])
            commit(t, i, 2, 0., 1, 1.)
            with self.assertRaises(ValueError):
                q.settle(replace(t.frames[-1], action=0))
            q.settle(t.frames[-1])
        self.assertTrue(any(recall.rules.verified(p) for p in recall.rules.evidence))
        recall.config = replace(recall.config, frames=1)
        q = recall.prepare(prefix(5), 5, State([0]), demand())
        np.testing.assert_equal(q.stage_states(np.zeros((1, 1)), [1]), 0.)
        self.assertFalse(q.trace)
        with self.assertRaises(ValueError):
            StageRecall(StageRecallConfig(search=PointerSearchConfig(relay_width=2)), 1, StageBridge())

    def test_planner_changes_choice_without_overwriting_physics_or_bypassing_credit(self):
        bridge = StageBridge(min_factor_support=2, min_stage_confidence=.5)
        bridge._obs_dim = bridge._ext_dim = 1
        bridge.demand = demand()
        planner = SequenceSearchPlanner(horizon=1, step_stride=1, beam_width=2,
                                        stage_bridge=bridge, stage_bonus_weight=1.)
        state = State([0.])

        def plan():
            return planner.plan(state, IdentityWorld(), FlatValue(), None, (0, 1), np.zeros(0))

        with bridge.evaluation():
            self.assertEqual(plan().first_action, 0)
            train().prepare(prefix(5), 5, state, bridge.demand)
            self.assertEqual(plan().first_action, 0)
            bridge.belief = WiringBelief((StageBelief(10, 3., 2),),
                                         (FactorBelief(10, 0, 2, 2, 2, 1.),))
            choice = plan()
            self.assertEqual(choice.first_action, 1)
            self.assertEqual(choice.components["local_action"], 0)
            self.assertGreater(choice.components["stage_bonus"], 0.)
            np.testing.assert_equal(choice.states[0].as_array(), [0.])
            self.assertNotIn("stage_query", choice.states[0].info)
            bridge.demand = None
            self.assertEqual(plan().first_action, 0)

    def test_collect_and_evaluate_isolate_real_history(self):
        with self.assertRaises(ValueError):
            build_search_system(Stream, stage_recall=StageRecallConfig())
        cfg = SystemConfig(max_episode_steps=3, horizon=1, stage_search=True)
        m = build_search_system(Stream, cfg, stage_recall=StageRecallConfig(), node_circuit_gpu=False)
        # Exercise a known demand without training a second stage partitioner.
        m.stage_bridge.plan_stage = lambda source: demand()
        m.behavior.act = lambda state, history: int(state.vector[0] == 0.)
        m.collect_round(3)
        self.assertFalse(m.planner.stage_recall.rules.evidence)
        m.world.weights = np.zeros(1)
        m.world.predict = lambda state, action, history: State([0.])
        rows = m.collect_round(12)
        self.assertEqual(len(rows) + 3, len(m.experience_tree.frames))
        self.assertNotIn("stage_recall", rows[3].info)
        rules = m.planner.stage_recall.rules
        self.assertTrue(any(rules.verified(p) for p in rules.evidence))
        self.assertIsNone(rules.pending)
        m.world.weights = None
        saved = pickle.dumps((rules, m.experience_tree))
        m.evaluate(4, details=True)
        self.assertEqual(saved, pickle.dumps((rules, m.experience_tree)))
