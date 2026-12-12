"""Check the whole passage, including frozen evaluation and the next demand."""
import unittest

import numpy as np

from core.arch import Signal, StageBridge, SystemConfig, build_search_system, SequenceSearchPlanner, State
from core.arch.stage_bridge import PassageCredit, StageMacroEdge
from core.arch.stage_feedback import FactorBelief
from core.arch.stage_returns import StageReturns
from core.arch.stage_values import ArrivalValue, arrival_values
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
    def test_delayed_credit_crosses_cuts_without_repeating_a_vote(self):
        ledger = StageReturns(4, 0.5)
        key = ("a", "b", 1, True, False)
        ledger.observe(key, 1, 2, Signal(dopamine=1), False, False)
        ledger.observe(key, 1, 1, Signal(), True, False)
        ledger.observe(None, None, None, Signal(), True, False)
        self.assertEqual(len(ledger.pending), 1)
        self.assertEqual(ledger.pending[0].predicted_hit, 2)
        ledger.observe(None, None, None, Signal(pain=1), False, True)
        self.assertEqual(ledger.settled, 1)
        self.assertEqual(ledger.estimates[key][1].mean, 0.875)
        self.assertFalse(ledger.supported(key, 1, 1, (0, 1)))
        ledger.observe(key, 0, None, Signal(dopamine=1), False, True)
        self.assertFalse(ledger.supported(key, 0, 1, (0, 1)))  # separate episodes
        self.assertFalse(ledger.supported(key, 1, 1, (0, 1)))
        self.assertFalse(ledger.supported(key, 0, 2, (0, 1)))
        ledger.observe(key, 0, 3, Signal(), False, False)
        ledger.reset_episode()
        self.assertEqual(ledger.censored, 1)
        self.assertEqual(ledger.settled, 2)

    def test_delayed_contrasts_count_episodes_and_abstain_on_uncertainty(self):
        ledger = StageReturns(1, 1.)
        key = ("start", "goal", 2, False, False)
        for reward in (3., -2.):
            for _ in range(6):
                ledger.observe(key, 0, 1, Signal(dopamine=max(reward, 0.)), True, False)
                ledger.observe(key, 1, 1, Signal(dopamine=max(-reward, 0.)), True, False)
            ledger.reset_episode()
        pair = ledger.contrasts[key][0, 1]
        self.assertEqual(pair.count, 2)
        self.assertGreater(pair.mean, 0.)
        self.assertFalse(ledger.supported(key, 0, 2, (0, 1)))

    def test_delayed_gate_and_intermediate_hit_follow_selected_beam(self):
        class World:
            def predict_batch(self, states, actions, histories):
                # Only the first prediction can satisfy the demand.
                return np.column_stack((actions * (states[:, 1] == 0), np.ones(len(actions))))

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), np.zeros(len(states))

        bridge = two_stage_bridge()
        bridge.returns = StageReturns(1, 1.)
        key = bridge.return_key()
        planner = SequenceSearchPlanner(horizon=2, step_stride=1, stage_bridge=bridge)

        def plan():
            return planner.plan(State([0., 0.]), World(), Value(), None,
                                (0, 1), np.zeros(0))

        self.assertEqual(plan().components["stage_bonus"], 0.)
        for _ in range(2):
            bridge.returns.observe(key, 0, None, Signal(pain=1), True, False)
            bridge.returns.observe(key, 1, 1, Signal(dopamine=1), True, True)
        self.assertEqual(plan().first_action, 1)
        self.assertEqual(bridge._hit_step, 1)
        self.assertTrue(any(w.action == 1 for w in bridge._last_trace.wired))
        bridge.returns.horizon = 3
        bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(), False, action=1)
        self.assertEqual(bridge.returns.pending[0].key, key)
        before = bridge.returns.diagnostics()
        with bridge.evaluation():
            bridge.begin_episode()
            bridge.observe_step(np.zeros(2), np.ones(2), Signal(pain=1), True)
        self.assertEqual(bridge.returns.diagnostics(), before)
        bridge.observe_step(np.zeros(2), np.zeros(2), Signal(), False)
        bridge.observe_step(np.zeros(2), np.zeros(2), Signal(pain=1), True)
        self.assertAlmostEqual(bridge.returns.estimates[key][1].mean, 1. / 3)
        # A reversal in the estimated advantage vetoes the guided action.
        for _ in range(5):
            bridge.returns.observe(key, 0, None, Signal(dopamine=20), True, False)
            bridge.returns.observe(key, 1, 1, Signal(), True, True)
        self.assertTrue(bridge.returns.supported(key, 0, 2, (0, 1)))
        self.assertEqual(plan().first_action, 0)
        self.assertEqual(bridge._last_action, 0)

        # Split credit must record the same intermediate hit without
        # relying on the delayed return veto being activated.
        bridge.returns = None
        bridge.split_credit = True
        bridge._stage_edges["start"] = [
            StageMacroEdge("start", "jump_0", 0, .5, True, 4., .5, 5,
                           10, 5, ArrivalValue(5, 4., 4.))
        ]
        bridge.begin_episode()
        bridge.passage_credit[bridge.return_key()] = PassageCredit(4, 4, 4)
        self.assertEqual(plan().first_action, 1)
        self.assertEqual(bridge._hit_step, 1)
        self.assertTrue(any(w.action == 1 for w in bridge._last_trace.wired))

    def test_first_hit_feedback_uses_scored_window_and_skips_held_root(self):
        class World:
            def predict_batch(self, states, actions, histories):
                # Action 1 hits on frame one, action 0 only after the scoring window.
                step = states[:, 1] + 1
                return np.column_stack((np.where(step == 1, actions, 1 - states[:, 0]), step))

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), np.zeros(len(states))

        bridge = two_stage_bridge()
        bridge.reward_mode = "first"
        planner = SequenceSearchPlanner(horizon=1, max_horizon=2, step_stride=1,
                                        beam_width=2, stage_bridge=bridge)
        events = []
        planner.stage_action_sink = events.append

        def plan(root):
            return planner.plan(State([root, 0.]), World(), Value(), None, (0, 1), np.zeros(0))

        self.assertEqual(plan(0.).first_action, 1)
        self.assertEqual(len(events), 1)
        branches = events[0]["branches"]
        self.assertFalse(branches[1]["terminal"])
        self.assertTrue(branches[0]["terminal"])
        self.assertIsNone(branches[0]["hit"])
        self.assertEqual(branches[1]["hit"], 1)
        self.assertEqual(bridge._hit_step, 1)
        self.assertEqual([w.action for w in bridge._last_trace.wired], [1])
        self.assertEqual(plan(1.).components["stage_bonus"], 0.)
        self.assertFalse(bridge._last_trace.wired)
        self.assertEqual(len(events), 1)
        planner.stage_action_sink = None
        self.assertEqual(plan(0.).first_action, 1)
        self.assertEqual([w.action for w in bridge._last_trace.wired], [1])

    def test_pruned_local_action_is_recovered_without_second_commit(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return np.eye(2)[1 - actions]

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), states[:, 1]

        bridge = two_stage_bridge()
        plans = []
        planner = SequenceSearchPlanner(
            horizon=1, step_stride=1, beam_width=1, value_weight=.01,
            stage_bonus_weight=.1, stage_bridge=bridge,
        )
        planner.selected_path_sink = plans.append
        original_plan = planner.plan
        calls = []

        def traced(*args):
            calls.append(1)
            return original_plan(*args)

        planner.plan = traced
        plan = planner.plan(State([0., 0.]), World(), Value(), None, (0, 1), np.zeros(0))
        self.assertEqual(len(calls), 1)
        self.assertEqual(plan.first_action, 1)
        self.assertEqual(plan.components["retained_local_action"], 1)
        self.assertEqual(plan.components["local_action"], 0)
        self.assertAlmostEqual(plan.components["local_cost_gap"], .01)
        self.assertEqual((planner.stage_changes, planner.stage_decisions), (1, 1))
        self.assertEqual(len(plans), 1)
        self.assertEqual(bridge._last_action, 1)

        # A fitted advantage of one return unit at 10% cannot overrule
        # a whole unit of local value, independent of the cost scale.
        from dataclasses import replace
        bridge.demand = replace(bridge.demand, utility=1.)
        plan = planner.plan(State([0., 0.]), World(), Value(), None, (0, 1), np.zeros(0))
        self.assertEqual(plan.first_action, 0)
        self.assertEqual(planner.stage_changes, 1)

    def test_reward_is_limited_per_branch_and_real_passage(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return np.eye(2)[1 - actions]

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), np.zeros(len(states))

        bridge = two_stage_bridge()
        planner = SequenceSearchPlanner(
            horizon=4, step_stride=2, gamma=0.5, stage_bridge=bridge, beam_width=2,
        )

        def run():
            return planner.plan(State([0., 0.]), World(), Value(), None,
                                (0, 1), np.zeros(0)).components["stage_bonus"]

        with bridge.evaluation():
            self.assertEqual(run(), 1.875)
            bridge.reward_mode = "first"
            self.assertEqual(run(), 1.)
            bridge.reward_mode = "consume"
            self.assertEqual(run(), 1.)
            self.assertEqual(run(), 1.)  # speculative hits do not close a passage
            bridge.observe_step(np.array([.3, 0.]), np.array([.6, 0.]), Signal(), False)
            bridge.observe_step(np.array([.6, 0.]), np.array([.3, 0.]), Signal(), False)
            self.assertTrue(bridge.demand_met)
            self.assertEqual(run(), 0.)
            bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(), False)
            self.assertFalse(bridge.demand_met)
            self.assertEqual(run(), 2.)
        self.assertFalse(bridge.demand_met)
        planner._stage_cooldown_left = 3
        planner.begin_episode()
        self.assertEqual(planner._stage_cooldown_left, 0)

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

    def test_selected_path_preserves_stride_and_ancestry_after_pruning(self):
        class World:
            def predict_batch(self, states, actions, histories):
                return states * 2 + actions[:, None]

        class Value:
            def predict_batch(self, states):
                return np.zeros(len(states)), -np.abs(states[:, 0] - 19.)

        planner = SequenceSearchPlanner(horizon=6, max_horizon=6, step_stride=2, fine_steps=1,
                                        beam_width=3, hop_steps=2, value_weight=1.)
        def run():
            return planner.plan(State([0.]), World(), Value(), None, (0, 1), np.zeros(0))

        baseline = run()
        paths = []
        planner.selected_path_sink = paths.append
        observed = run()
        self.assertEqual(observed.components, baseline.components)
        self.assertEqual(observed.first_action, paths[0][0][0])
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(paths[0]), 6)
        value = 0
        for action, state, risk in paths[0]:
            value = value * 2 + action
            self.assertEqual(state[0], value)
            self.assertEqual(risk, 0.)

    def test_predicted_cut_respects_refractory_without_advancing_cursor(self):
        from probes.architecture_stage_forks import predicted_path

        bridge = two_stage_bridge()
        bridge._step_index, bridge._last_cut_step = 5, 4
        path = [(0, np.array([1., 0.]), 0.), (1, np.array([1., 1.]), 0.)]
        record = predicted_path(bridge, State([0., 0.]), path, "jump_1")
        self.assertEqual((record["delay"], record["reached"]), (2, True))
        self.assertEqual((bridge._step_index, bridge._last_cut_step), (5, 4))

    def test_arrival_keeps_crossing_separate_from_pre_action_features(self):
        bridge = StageBridge(min_cut_gap=2)
        bridge.admitted = {"x": 1.}
        path = Trajectory((
            StageStep(((0, 1.),), ("x",), next_readings=((0, 2.),)),
            StageStep(((0, 2.),), ("x",), next_readings=((0, 3.),)),
            StageStep(((0, 3.),), ("x",), "terminal", next_readings=((0, 99.),)),
        ))
        a, b = build_passage_memory(bridge._gated_trajectories((path,)),
                                    bridge.admitted, (0,)).segments
        self.assertEqual(a.arrival, b.entry)
        self.assertEqual(b.summary, (2.5,))
        self.assertEqual(b.displacement, (1.,))
        self.assertEqual(b.crossing_delta, (96.,))
        self.assertEqual(b.arrival, (99.,))
        self.assertEqual(b.support, 2)
        bare = Trajectory((StageStep(((0, 3.),), (), "terminal"),))
        self.assertEqual(build_passage_memory((bare,), {}, (0,)).segments[0].arrival, ())

    def test_follow_up_starts_after_first_exit_and_ignores_later_targets(self):
        from probes.architecture_stage_forks import boundary_record

        def step(i, reward, hits=(), done=False):
            return np.array([i]), np.array([i+1]), Signal(dopamine=reward), done, hits
        path = [step(0, 100, ("a",)), step(1, 1), step(2, 5, ("b",)),
                step(3, 3), step(4, 4, done=True)]
        hit = boundary_record(path, 1, 2, "b")
        self.assertEqual((hit["delay"], hit["duration"], hit["arrival"]), (2, 2, [3]))
        self.assertEqual((hit["net"], hit["follow_return"]), (6, 7))
        self.assertFalse(boundary_record(path, 0, 4, "b")["reached"])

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
        self.assertEqual(memory.segments[0].entry, (1.,))
        self.assertEqual(memory.segments[0].displacement, (19.,))
        self.assertEqual(memory.segments[-1].displacement, (0.,))

    def test_opposite_paths_keep_direction_despite_equal_medians(self):
        def path(values):
            return Trajectory(tuple(
                StageStep(((0, value),), ("end",) if i == 2 else ())
                for i, value in enumerate(values)
            ))
        a, b = build_passage_memory(
            (path([1, 2, 3]), path([3, 2, 1])), {"end": 1.}, (0,),
        ).segments
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(a.displacement, (2.,))
        self.assertEqual(b.displacement, (-2.,))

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

    def test_reach_denominator_includes_failures_and_pruned_siblings(self):
        bridge = StageBridge(min_support=2, stage_horizon=1)
        bridge._obs_dim = bridge._ext_dim = 2
        rows = ([("start", "b", (0, 3), True, 100.)] * 5
                + [("start", "c", (1, 2), True, 1.)] * 30
                + [("start", "other", (2, 3), True, 1.)]
                + [("start", "b", (2, 3), False, 100.)] * 4
                + [("start", "fail", (2, 3), False, 0.)] * 60)
        bridge._build_stage_edges(rows, np.zeros(2), set(), arrivals={
            ("start", "b"): ArrivalValue(5, 1., 1.),
            ("start", "c"): ArrivalValue(30, -1., -1.),
        })
        edges = {e.dst_stage: e for e in bridge._stage_edges["start"]}
        self.assertEqual({k: e.success_prob for k, e in edges.items()}, {"b": .05, "c": .3})
        self.assertEqual(edges["b"].support, 9)
        self.assertEqual(bridge.plan_stage("start").confidence, .05)

    def test_arrival_excludes_prefix_and_unfinished_future_but_counts_pain(self):
        def step(reward, tags=(), terminal=False, pain=0.):
            return StageStep(((0, 0.),), tags, "terminal" if terminal else "commit",
                             dopamine=reward, pain=pain)
        paths = (
            Trajectory((step(999), step(1, ("x",)), step(4, terminal=True))),
            Trajectory((step(0, terminal=True, pain=1),)),
            Trajectory((step(100, ("x",)), step(100))),
        )
        memory = build_passage_memory(paths, {"x": 1.}, (0,))
        edges, defaults = arrival_values(memory, paths, .5)
        self.assertEqual(edges["start", "x"], ArrivalValue(1, 3., 2.))
        self.assertEqual(defaults["pass"], edges["start", "x"])

    def test_graph_bonus_uses_advantage_once_and_arrival_credit_cannot_replace_it(self):
        bridge = two_stage_bridge()
        bridge.stage_horizon = 8
        bridge.stage_gamma = 1.
        bridge._stage_edges = {
            "start": [StageMacroEdge("start", "jump_0", 0, .5, True, 500., .5, 5,
                                    10, 5, ArrivalValue(5, 20., 1.))],
            "jump_0": [StageMacroEdge("jump_0", "start", 1, .5, True, 500., .5, 5,
                                     10, 5, ArrivalValue(5, 20., 2.))],
        }
        bridge.begin_episode()
        d = bridge.demand
        self.assertEqual(d.stage_value, 20.)
        self.assertEqual(d.utility, .25 * (1. + .5 * 2.))
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [.25, 0.])
        bridge.record_decision(np.zeros(2), 1, {1: np.array([1., 0.])})
        bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(dopamine=0.), False)
        self.assertEqual(bridge.belief.value_of(d.stage_id), .25)
        bridge.begin_episode()
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [.25, 0.])
        bridge._stage_edges["start"] = [
            StageMacroEdge("start", "jump_0", 0, .5, True, 500., .5, 5, 10, 5)
        ]
        bridge.stage_horizon = 1
        bridge.begin_episode()
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [0., 0.])

    def test_missing_predicate_does_not_erase_conditional_arrivals(self):
        stats = PassageCredit()
        for _ in range(8):
            stats = stats.observe(True, True)
        stats = stats.observe(False, False).observe(False, True)
        self.assertEqual(stats.realization, .8)
        self.assertEqual(stats.conditional_arrival, 1.)
        self.assertAlmostEqual(stats.weight(38 / 43, 2), .8 * 5 / 43)
        self.assertEqual(stats.weight(38 / 43, 9), 0.)
        self.assertEqual(stats.weight(1., 2), 0.)

    def test_split_credit_counts_other_exit_but_not_exploration_or_eval(self):
        bridge = two_stage_bridge()
        bridge.split_credit = True
        bridge.stage_horizon = 1
        bridge._stage_edges["start"] = [
            StageMacroEdge("start", "jump_0", 0, .5, True, 4., .5, 5,
                           10, 5, ArrivalValue(5, 4., 4.))
        ]
        def passage(nxt, action=1):
            bridge.begin_episode()
            bridge.record_decision(np.zeros(2), 1, {1: np.array([1., 0.])})
            bridge.observe_step(np.zeros(2), np.array(nxt), Signal(), False, action=action)

        passage([1., 0.], action=0)
        with bridge.evaluation():
            passage([1., 0.])
        self.assertFalse(bridge.passage_credit)
        for _ in range(2):
            passage([1., 0.])
        passage([0., 1.])
        bridge.begin_episode()
        key = bridge.return_key()
        self.assertEqual(bridge.passage_credit[key], PassageCredit(3, 2, 2))
        self.assertAlmostEqual(bridge.stage_bonus(np.eye(2))[0], 1. / 6)
        # The same factor is realized before an alternative boundary.
        bridge.record_decision(np.zeros(2), 1, {1: np.array([1., 0.])})
        bridge.observe_step(np.zeros(2), np.array([.5, 0.]), Signal(), False, action=1)
        bridge.observe_step(np.array([.5, 0.]), np.array([.5, 1.]), Signal(), False)
        self.assertEqual(bridge.passage_credit[key], PassageCredit(4, 3, 2))
        bridge.begin_episode()
        bridge._current_stage = "different"
        self.assertEqual(bridge.stage_bonus(np.eye(2)).tolist(), [0., 0.])

    def test_validated_plan_is_not_carried_into_another_source(self):
        bridge = two_stage_bridge()
        bridge.persist_validated_demand = True
        bridge._validated_demand = bridge.demand
        self.assertTrue(bridge._restore_validated_demand())
        bridge.observe_step(np.zeros(2), np.array([1., 0.]), Signal(), False)
        self.assertEqual(bridge.demand.stage_signal, "jump_1")
        self.assertFalse(bridge._restore_validated_demand())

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
