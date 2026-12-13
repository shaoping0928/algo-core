"""Tests for chained multi-hop SequenceSearchPlanner and BidirectionalVirtualNodeDAG."""
import unittest

import numpy as np

from core.arch import (
    BidirectionalVirtualNodeDAG,
    InputNovelty,
    ScorePolicy,
    SequenceSearchPlanner,
    Signal,
    State,
    StateTransition,
    StaticStateFeatures,
    VirtualBridgeAdvisor,
    VirtualNode,
    build_search_system,
    make_flappy_env,
)


class _TrapWorld:
    """Deterministic 2-action world where a low-value detour leads to a high-value goal."""

    def predict_batch(self, states, actions, histories):
        s = np.asarray(states, dtype=float)
        act = np.asarray(actions, dtype=float)
        nxt = s.copy()
        nxt[:, 0] = nxt[:, 0] + np.where(act > 0.5, 1.0, -1.0)
        nxt[:, 1] = nxt[:, 1] + 1.0
        return nxt


class _TrapValue:
    """Deceptive value: x < 0 has small positive value, but x == +3 has huge value."""

    def intensities_batch(self, states):
        s = np.asarray(states, dtype=float)
        x = s[:, 0]
        # At x == -1 or -2, small reward (+1.0), at x == +1 or +2, slight penalty (-0.5),
        # but at x >= 3, huge reward (+100.0).
        val = np.where(x >= 3.0, 100.0, np.where(x < 0.0, 1.0, -0.5))
        pain = np.zeros(len(s), dtype=float)
        return pain, val

    def intensities(self, state):
        pain, val = self.intensities_batch(np.asarray(state.as_array()).reshape(1, -1))
        return float(pain[0]), float(val[0])


class ChainedSequenceSearchTests(unittest.TestCase):
    def test_hop_steps_defers_pruning_to_hop_boundaries(self):
        world = _TrapWorld()
        value = _TrapValue()
        root = State(np.array([0.0, 0.0], dtype=float))

        # With beam_width=1 and hop_steps=0, per-step pruning at step 0 picks x=-1 (val=+1)
        # over x=+1 (val=-0.5), so it never reaches x=+3.
        greedy_planner = SequenceSearchPlanner(
            horizon=3,
            beam_width=1,
            value_weight=1.0,
            risk_weight=0.0,
            hop_steps=0,
        )
        greedy_plan = greedy_planner.plan(
            root, world, value, None, (0, 1), np.zeros(4, dtype=float),
        )
        self.assertEqual(greedy_plan.actions[0], 0)

        # With beam_width=1 and hop_steps=3, pruning is deferred until the hop boundary
        # at step 3, so all 2^3=8 trajectories are explored and x=+3 (action 1) wins.
        chained_planner = SequenceSearchPlanner(
            horizon=3,
            beam_width=1,
            value_weight=1.0,
            risk_weight=0.0,
            hop_steps=3,
        )
        chained_plan = chained_planner.plan(
            root, world, value, None, (0, 1), np.zeros(4, dtype=float),
        )
        self.assertEqual(chained_plan.actions[0], 1)
        self.assertGreater(chained_plan.components["last_value"], 50.0)

    def test_build_search_system_wires_hop_steps(self):
        sys = build_search_system(
            make_flappy_env(),
            hop_steps=3,
        )
        self.assertEqual(sys.planner.hop_steps, 3)

    def test_hop_steps_with_selected_path_sink_handles_slice_ancestry(self):
        world = _TrapWorld()
        value = _TrapValue()
        root = State(np.array([0.0, 0.0], dtype=float))
        captured = []
        planner = SequenceSearchPlanner(
            horizon=3,
            step_stride=1,
            beam_width=1,
            value_weight=1.0,
            risk_weight=0.0,
            hop_steps=3,
        )
        planner.selected_path_sink = captured.append
        plan = planner.plan(root, world, value, None, (0, 1), np.zeros(4, dtype=float))
        self.assertEqual(plan.actions[0], 1)
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]), 3)

    def test_negative_entry_update_is_not_discarded_as_unsupported(self):
        from types import SimpleNamespace

        world = _TrapWorld()
        value = _TrapValue()
        root = State(np.array([0.0, 0.0], dtype=float))

        class _StubBridge:
            read_only = True
            reward_mode = "repeat"
            demand = SimpleNamespace(stage_signal="s1", factor_id=0, pre_exit=False)
            _last_cut_step = None
            returns = None
            split_credit = False
            action_contrast = False
            _pending_nodes = ()

            def stage_bonus(self, states):
                return np.zeros(len(states), dtype=float)

            def factor_satisfied(self, states):
                return np.zeros(len(states), dtype=bool)

        class _PenaltyAdvisor:
            active = True

            def score(self, _root, _ancestry, first_action, _n_actions):
                # Penalize action 0 (which baseline picks at horizon=1) while leaving action 1 at 0.0
                return np.where(first_action == 0, -50.0, 0.0)

            def record(self, *args, **kwargs):
                pass

        planner = SequenceSearchPlanner(
            horizon=1,
            beam_width=4,
            value_weight=1.0,
            risk_weight=0.0,
            stage_bridge=_StubBridge(),
            stage_bonus_weight=0.05,
        )
        planner.entry_advisor = _PenaltyAdvisor()
        plan = planner.plan(root, world, value, None, (0, 1), np.zeros(4, dtype=float))
        self.assertEqual(plan.actions[0], 1)

    def test_input_novelty_handles_legacy_pickle_without_scale(self):
        nov = InputNovelty(precision=1, auto_scale=True)
        del nov._scale
        score = nov.score(np.array([1.0, 2.0]))
        self.assertEqual(score, 1.0)


class BidirectionalVirtualNodeDAGTests(unittest.TestCase):
    def test_fit_transitions_bridge_intersection_and_difference(self):
        # Build synthetic transitions with clear forward/backward structure
        # Start 1 -> {10, 11, 12}, Start 2 -> {11, 12, 13}, Goal 20 <- {11, 12, 14}
        pairs = []
        for _ in range(15):
            for mid in (10, 11, 12):
                pairs.append((1, mid))
            for mid in (11, 12, 13):
                pairs.append((2, mid))
            for mid in (11, 12, 14):
                pairs.append((mid, 20))
        # Add background noise so global_p is realistic and lift > 1.5
        for bg in range(30, 50):
            pairs.append((bg, bg + 1))

        dag = BidirectionalVirtualNodeDAG(
            vocab_size=60,
            min_trigger_count=5,
            min_pair_count=3,
            min_lift=1.2,
            min_shared_members=2,
        )
        dag.fit_transitions(pairs)

        post1 = dag.forward_node(1)
        post2 = dag.forward_node(2)
        pre20 = dag.backward_node(20)
        self.assertIsInstance(post1, VirtualNode)
        self.assertIsInstance(post2, VirtualNode)
        self.assertIsInstance(pre20, VirtualNode)
        self.assertEqual(post1.members, frozenset({10, 11, 12}))
        self.assertEqual(pre20.members, frozenset({11, 12, 14}))

        # Bidirectional bridge: Post(1) ∩ Pre(20) == {11, 12}
        bridge = dag.bridge_lookup(1, 20)
        bridge_syms = {sym for sym, _w in bridge}
        self.assertEqual(bridge_syms, {11, 12})

        # Intersection and difference
        inter = dag.derive_intersection(post1.node_id, post2.node_id)
        self.assertIsNotNone(inter)
        self.assertEqual(inter.members, frozenset({11, 12}))
        diff = dag.derive_difference(post1.node_id, post2.node_id)
        self.assertIsNotNone(diff)
        self.assertEqual(diff.members, frozenset({10}))

        # Containing virtual nodes lookup
        containing = dag.containing_virtual_nodes(11, direction="forward")
        self.assertGreaterEqual(len(containing), 3)

        snap = dag.snapshot()
        self.assertGreater(snap["total_nodes"], 0)
        self.assertGreater(snap["forward_nodes"], 0)
        self.assertGreater(snap["backward_nodes"], 0)

    def test_fit_sequence_and_refine_virtual_node(self):
        # Sequence where trigger 1 transitions to 2, 3, 4, 5,
        # with {2, 3} continuing to 10 and {4, 5} continuing to 20.
        seq = []
        for _ in range(12):
            seq.extend([1, 2, 10, 30, 1, 3, 10, 31, 1, 4, 20, 32, 1, 5, 20, 33])
        # Add background variety
        for bg in range(40, 55):
            seq.extend([bg, bg + 1])

        dag = BidirectionalVirtualNodeDAG(
            vocab_size=70,
            min_trigger_count=5,
            min_pair_count=3,
            min_lift=1.2,
            min_shared_members=2,
        )
        dag.fit_sequence(seq)
        post1 = dag.forward_node(1)
        self.assertIsNotNone(post1)
        children = dag.refine_virtual_node(
            post1.node_id,
            max_splits=2,
            min_member_support=4,
            min_split_dissimilarity=0.4,
        )
        self.assertEqual(len(children), 2)
        child_sets = {c.members for c in children}
        self.assertEqual(child_sets, {frozenset({2, 3}), frozenset({4, 5})})
        evicted = dag.prune_under_pressure(0.8)
        self.assertGreaterEqual(evicted, 0)

    def test_virtual_bridge_advisor_scores_goal_precursors(self):
        rng = np.random.default_rng(7)
        transitions = []
        # Create trajectories: x=0 -> x=0.5 -> x=1.0 (dopamine=10.0)
        # vs decoy: x=0 -> x=-0.5 -> x=-1.0 (dopamine=0.0)
        for ep in range(15):
            for step, (s0, s1, rew) in enumerate([
                (0.0, 0.5, 0.0),
                (0.5, 1.0, 10.0),
                (0.0, -0.5, 0.0),
                (-0.5, -1.0, 0.0),
            ]):
                noise = float(rng.normal(0.0, 0.02))
                transitions.append(
                    StateTransition(
                        state=State(np.array([s0 + noise, 0.0])),
                        action=1 if s1 > s0 else 0,
                        next_state=State(np.array([s1 + noise, 0.0])),
                        signal=Signal(dopamine=rew, pain=0.0),
                        episode=ep,
                        step=step,
                    )
                )
        advisor = VirtualBridgeAdvisor(n_bins=5, min_trigger_count=3, min_pair_count=2, min_lift=1.05)
        advisor.fit(transitions)
        root = np.array([0.0, 0.0])
        cands = np.array([[0.5, 0.0], [-0.5, 0.0], [1.0, 0.0]])
        scores = advisor.score_batch(root, cands)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[2], 1.0)

    def test_static_features_min_next_corr_retains_transition_column(self):
        rng = np.random.default_rng(0)
        rows = []
        # Zero reward everywhere, but extra col 2 predicts next_state[0] - state[0]
        for step in range(40):
            x0 = float(rng.uniform(-1.0, 1.0))
            x1 = float(rng.uniform(-1.0, 1.0))
            x2 = float(np.cos(3.0 * x0))
            nx0 = x0 + 0.5 * x2
            rows.append(
                StateTransition(
                    state=State(np.array([x0, x1, x2])),
                    action=0,
                    next_state=State(np.array([nx0, x1, x2])),
                    signal=Signal(dopamine=0.0, pain=0.0),
                    episode=0,
                    step=step,
                )
            )
        strict = StaticStateFeatures(core_cols=[0, 1], min_extra_corr=0.1, min_next_corr=0.0)
        strict.fit(rows)
        self.assertNotIn(2, strict.keep_cols)

        aware = StaticStateFeatures(core_cols=[0, 1], min_extra_corr=0.1, min_next_corr=0.2)
        aware.fit(rows)
        self.assertIn(2, aware.keep_cols)

    def test_build_search_system_wires_virtual_bridge(self):
        sys = build_search_system(
            make_flappy_env(),
            virtual_bridge=True,
            virtual_bridge_weight=0.5,
            node_min_next_corr=0.2,
            node_max_next_cols=4,
            novelty_mask_drift=True,
            stage_risk_guard=0.05,
            stage_cooldown_steps=2,
        )
        self.assertIsNotNone(sys.virtual_bridge)
        self.assertEqual(sys.planner.virtual_bridge_weight, 0.5)
        self.assertEqual(sys.planner.stage_risk_guard, 0.05)
        self.assertEqual(sys.planner.stage_cooldown_steps, 2)
        self.assertTrue(sys.novelty.mask_drift)
        self.assertEqual(sys.value.feature_extractor.max_next_cols, 4)

    def test_score_policy_stage_risk_guard_blocks_risky_override(self):
        policy = ScorePolicy(
            risk_weight=10.0,
            value_weight=0.0,
            stage_bonus_weight=5.0,
            stage_risk_guard=0.05,
        )
        # Candidate 0 is safe (risk=0.01, stage=0.0);
        # Candidate 1 is riskier (risk=0.20, stage=1.0) -> exceeds guard (0.19 > 0.05)
        cost, _local, _risk, _val = policy.score(
            cand_max_pain=np.array([0.01, 0.20]),
            cand_sum_pain=np.array([0.0, 0.0]),
            cand_last_val=np.array([0.0, 0.0]),
            cand_sum_val=np.array([0.0, 0.0]),
            cand_sum_disc=np.array([1.0, 1.0]),
            cand_stage=np.array([0.0, 1.0]),
        )
        self.assertLess(cost[0], cost[1])

    def test_input_novelty_masked_cols_ignores_clock(self):
        nov = InputNovelty(precision=1, mask_drift=True)
        nov.set_masked_cols([2])
        s1 = nov.observe(np.array([0.0, 0.0, 1.0]))
        s2 = nov.observe(np.array([0.0, 0.0, 99.0]))
        # Because col 2 is masked, s2 hits the exact same bucket as s1!
        self.assertGreater(s1, s2)
        self.assertEqual(len(nov.counts), 1)

    def test_static_features_orthogonal_top_k_deduplicates_collinear(self):
        rng = np.random.default_rng(1)
        rows = []
        for step in range(40):
            x0 = float(rng.uniform(-1.0, 1.0))
            x1 = float(rng.uniform(-1.0, 1.0))
            x2 = float(np.cos(3.0 * x0))
            x3 = 2.0 * x2  # Collinear duplicate of col 2
            nx0 = x0 + 0.5 * x2
            rows.append(
                StateTransition(
                    state=State(np.array([x0, x1, x2, x3])),
                    action=0,
                    next_state=State(np.array([nx0, x1, x2, x3])),
                    signal=Signal(dopamine=0.0, pain=0.0),
                    episode=0,
                    step=step,
                )
            )
        topk = StaticStateFeatures(
            core_cols=[0, 1], min_extra_corr=0.1, min_next_corr=0.2, max_next_cols=1,
        )
        topk.fit(rows)
        extra_kept = [c for c in topk.keep_cols if c >= 2]
        self.assertEqual(len(extra_kept), 1)


if __name__ == "__main__":
    unittest.main()
