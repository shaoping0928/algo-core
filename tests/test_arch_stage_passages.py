"""Check the whole passage, including frozen evaluation and the next demand."""
import unittest

import numpy as np

from core.arch import Signal, StageBridge, SystemConfig, build_search_system
from core.arch.stage_bridge import StageMacroEdge
from core.arch.stage_feedback import FactorBelief
from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory


def two_stage_bridge():
    bridge = StageBridge(min_cut_gap=2)
    bridge._obs_dim = bridge._ext_dim = 2
    bridge.admitted = {"jump_0": 1.0, "jump_1": 1.0}
    bridge._jump_thresholds = np.array([0.5, 0.5])
    bridge._stage_edges = {
        "start": [StageMacroEdge("start", "jump_0", 0, 0.5, True, 4, 1, 5)],
        "jump_0": [StageMacroEdge("jump_0", "jump_1", 1, 0.5, True, 8, 1, 5)],
    }
    bridge._default_demand = bridge.plan_stage("start")
    first, second = bridge._default_demand, bridge.plan_stage("jump_0")
    bridge.belief = bridge.belief.replace_factors(tuple(
        FactorBelief(d.stage_id, d.factor_id, 3, 3, 3, 1.0)
        for d in (first, second)
    ))
    bridge.begin_episode()
    return bridge


class StagePassageTests(unittest.TestCase):
    def test_frozen_rollout_replans_and_changes_candidate_preference(self):
        bridge = two_stage_bridge()
        before = bridge.belief
        bridge.read_only = True
        candidates = np.eye(2)
        self.assertEqual(bridge.stage_bonus(candidates).tolist(), [1, 0])
        bridge.observe_step(np.zeros(2), candidates[0], Signal(dopamine=2), False)
        self.assertEqual(bridge.demand.stage_signal, "jump_1")
        self.assertEqual(bridge.stage_bonus(candidates).tolist(), [0, 2])
        bridge.observe_step(candidates[0], np.ones(2), Signal(), False)
        self.assertEqual(bridge._current_stage, "jump_0")  # refractory
        bridge.observe_step(np.ones(2), candidates[0], Signal(), False)
        self.assertEqual(bridge._current_stage, "jump_1")
        self.assertIs(bridge.belief, before)
        self.assertEqual(bridge.settlements, 0)
        self.assertEqual(bridge._pending_return, 0)
        bridge.begin_episode()
        self.assertEqual(bridge.demand.stage_signal, "jump_0")

    def test_earlier_committed_evidence_survives_an_unwired_last_step(self):
        bridge = two_stage_bridge()
        first = bridge.demand
        bridge.record_decision(np.zeros(2), 1, {1: np.array([1., 0.])})
        bridge.observe_step(np.zeros(2), np.array([0.3, 0.]), Signal(dopamine=1), False)
        bridge.record_decision(np.array([0.3, 0.]), 0, {0: np.zeros(2)})
        bridge.observe_step(np.array([0.3, 0.]), np.array([1., 0.]), Signal(dopamine=2), False)
        self.assertEqual(bridge.goal_hits, 1)
        self.assertEqual(bridge.belief.factor_of(first.stage_id, 0).support, 4)
        self.assertEqual(bridge.demand.stage_signal, "jump_1")


    def test_unexecuted_action_and_previous_passage_never_get_credit(self):
        bridge = two_stage_bridge()
        before = bridge.belief
        bridge.record_decision(np.zeros(2), 1, {1: np.array([1., 0.])})
        bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(), False, action=0)
        self.assertEqual(bridge.demand.stage_signal, "jump_1")
        bridge.observe_step(np.ones(2), np.ones(2), Signal(done=True), True)
        self.assertIs(bridge.belief, before)
        self.assertEqual(bridge.settlements, 0)

    def test_memory_includes_intervening_frames_and_drops_unfinished_tails(self):
        def step(v, tags=(), role="commit"):
            return StageStep(((0, v),), tags, role, dopamine=1)
        memory = build_passage_memory((
            Trajectory((step(1), step(3), step(20, ("x", "y")), step(6),
                        step(8, role="terminal"))),
            Trajectory((step(4, ("y",)), step(99))),
        ), {"x": 1, "y": 2}, (0,))
        self.assertEqual([
            (seg.source, seg.key_signal, seg.summary, seg.native_return)
            for seg in memory.segments
        ], [("start", "x", (3.,), 3), ("x", "terminal", (7.,), 2),
            ("start", "y", (4.,), 1)])
        self.assertEqual(memory.read(0, (0,)).expanded, ((0, 3.),))

    def test_verified_preference_requires_local_lift_and_same_polarity(self):
        bridge = StageBridge(min_support=1, prefer_validated_factor=True)
        bridge._obs_dim = bridge._ext_dim = 2
        goal = bridge._stage_id_for("z")
        bridge.belief = bridge.belief.replace_factors((
            FactorBelief(goal, 1, 5, 5, 5, 1.),
        ))
        rows = [("start", "z", (0, 1), True, 2.)] * 2 + [
            ("start", "z", (0, 3), True, 2.),
            ("start", "a", (2, 3), False, 0.),
        ]

        def choose(data):
            bridge._build_stage_edges(data, np.zeros(2), set())
            demand = bridge.plan_stage("start")
            self.assertEqual(demand.stage_id, goal)
            return demand.factor_id

        self.assertEqual(choose(rows), 1)
        bridge._predicates[goal, 1] = (False, False)
        self.assertEqual(choose(rows), 0)
        bridge._predicates[goal, 1] = (True, False)
        rows[-1] = ("start", "a", (2, 1), False, 0.)
        self.assertEqual(choose(rows), 0)

    def test_reaching_a_low_return_region_does_not_make_it_a_goal(self):
        bridge = two_stage_bridge()
        bridge.guard_stage_return = True
        # The last episode is an unfinished replay tail, not evidence.
        trajectories = tuple(
            Trajectory((
                StageStep(((0, 0.),), ("jump_1",)),
                StageStep(((0, 1.),), ("jump_0",)),
                StageStep(((0, 1.),), ("jump_0",)),
                StageStep(((0, 0.),), (), "terminal" if i < 3 else "commit"),
            )) for i in range(4)
        )
        bridge.memory = build_passage_memory(trajectories, bridge.admitted, (0,))
        bridge._measure_arrivals(
            [np.array([10., 2., 1., 0.])] * 3 + [np.array([0., 100., 100., 0.])],
            trajectories,
        )
        stats = bridge.diagnostics()["arrival_returns"]
        self.assertEqual(stats["jump_0"]["episodes"], 3)
        self.assertTrue(stats["jump_0"]["blocked"])
        self.assertFalse(stats["jump_1"]["blocked"])
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [0, 0])
        bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(), False)
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [0, 2])

    def test_macro_plan_accounts_for_reach_probability_of_earlier_steps(self):
        bridge = StageBridge(stage_horizon=2)
        bridge._obs_dim = 1
        bridge._stage_edges = {
            "start": [
                StageMacroEdge("start", "safe", 0, 0., True, 2., 1., 8),
                StageMacroEdge("start", "rare", 0, 0., False, 1., 0.01, 8),
            ],
            "rare": [StageMacroEdge("rare", "large", 0, 0., True, 20., 1., 8)],
        }
        self.assertEqual(bridge.plan_stage("start").stage_signal, "safe")

    def test_evaluate_replans_in_each_world_and_restores_training_cursor(self):
        class Env:
            obs_dim = 2
            action_space = (0, 1)

            def reset(self):
                self.t = 0
                return np.zeros(2)

            def step(self, action):
                self.t += 1
                return np.array([1., 0.]), Signal(dopamine=1), self.t == 2

        system = build_search_system(
            lambda seed: Env(), SystemConfig(horizon=1, max_episode_steps=2),
            stage_search=True, node_circuit_gpu=False,
        )
        bridge = two_stage_bridge()
        system.stage_bridge = system.planner.stage_bridge = bridge
        system.world.predict_batch = lambda states, actions, histories: np.eye(2)[actions]
        system.value.predict_batch = lambda states: (np.zeros(len(states)), np.zeros(len(states)))
        bridge._pending_return = 7
        before = bridge.belief
        system.node_bank.adapt_circuit = lambda errors: self.fail("evaluation fitted R/C")
        events = system.evaluate(worlds=2, details=True)["stage_events"]
        self.assertEqual([event["target"] for event in events], ["jump_0", "jump_1"] * 2)
        self.assertEqual([event["action"] for event in events], [0, 1] * 2)
        self.assertEqual(bridge._pending_return, 7)
        self.assertEqual(bridge._current_stage, "start")
        self.assertIs(bridge.belief, before)
        self.assertFalse(bridge.read_only)
        system.planner.stage_bonus_weight = 0.
        off = system.evaluate(worlds=1, details=True)["stage_events"]
        self.assertEqual([event["action"] for event in off], [0, 0])
        self.assertIs(bridge.belief, before)
