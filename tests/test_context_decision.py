"""Unit tests for ContextDrivenDecisionController unifying all context reserves."""
from __future__ import annotations

import unittest
import numpy as np


class ContextDrivenDecisionTests(unittest.TestCase):
    def test_controller_unifies_class_policy_virtual_dag_temp_memory_and_stage_tree(self):
        from class_policy import ClassLevelSequencePolicy
        from compression_tree import HierarchicalStageTree, LearnedDrillDownPolicy, SelfDiscoveredRoleExtractor
        from context_decision import ContextDrivenDecisionController
        from sequence_stage import HierarchicalSequenceStageModel
        from temp_context import TemporaryContextMemory
        from virtual_node_dag import BidirectionalVirtualNodeDAG

        # Structured synthetic stream with two recurring contexts and a 2-step bridge:
        #   context A: 10 -> 11 -> 12 -> 13 -> 14
        #   context B: 20 -> 21 -> 22 -> 23 -> 24
        seq = []
        for _ in range(40):
            seq.extend([10, 11, 12, 13, 14, 1, 2])
            seq.extend([20, 21, 22, 23, 24, 1, 2])
        tokens = np.asarray(seq, dtype=np.int32)

        pol = ClassLevelSequencePolicy(
            vocab_size=30, n_classes=6, n_singletons=2, feature_dim=8, window=3, seed=7,
        ).fit(tokens)
        dag = BidirectionalVirtualNodeDAG(
            vocab_size=30, min_trigger_count=5, min_pair_count=3, min_lift=1.2,
        ).fit_sequence(tokens)
        tcm = TemporaryContextMemory(
            vocab_size=30, assoc_window=6, top_assoc_per_sym=8, min_cooc=2,
        ).fit_associations(tokens, stride=1)

        # Build compression tree + learned drill policy over the stream
        stage_model = HierarchicalSequenceStageModel(
            vocab_size=30, feature_dim=8, window=3, n_regimes=4,
            min_dwell=4, hysteresis=1, ctx_len=3, chunk_len=60, seed=7,
        ).fit(tokens)
        chain, _obs, h_slow = stage_model.compress_to_stage_chain(tokens[:120])
        surp = stage_model._compute_local_surprises(tokens[:120])
        role_ext = SelfDiscoveredRoleExtractor(n_roles=3).fit_from_spans(
            [(tokens[st.start : st.end + 1], surp[st.start : st.end + 1], st.mean_state) for st in chain],
            stage_model.feature_map.embeddings_, stage_model.feature_map.salience_,
        )
        tree = HierarchicalStageTree.build_from_stage_chain(
            chain, tokens[:120], surp,
            stage_model.feature_map.embeddings_, stage_model.feature_map.salience_,
            role_ext, branch_factor=3,
        )
        drill_pol = LearnedDrillDownPolicy(step_cost=0.01)

        ctrl = ContextDrivenDecisionController(
            pol, dag, tcm, stage_tree=tree, drill_policy=drill_pol,
            active_inject_weight=0.3, bridge_weight=0.2,
        )
        tcm.reset()
        for sym in (10, 11, 12):
            tcm.observe(sym)
        cand, probs, info = ctrl.decide_distribution([10, 11, 12], h_slow[10], k=4)
        self.assertEqual(cand[0], 13)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertGreater(info["tree_visited"], 0.0)

    def test_learned_class_context_gate_updates_without_hardcoded_rules(self):
        from context_decision import LearnedClassContextGate

        gate = LearnedClassContextGate(n_classes=10, lr=0.8)
        self.assertAlmostEqual(gate.class_gate(2), 0.5)
        self.assertAlmostEqual(gate.class_gate(7), 0.5)
        for _ in range(15):
            gate.update(2, -1.0)
            gate.update(7, +1.0)
        self.assertLess(gate.class_gate(2), 0.2)
        self.assertGreater(gate.class_gate(7), 0.8)

    def test_committed_prefix_predictions_are_independent_of_symbol_source(self):
        from class_policy import ClassLevelSequencePolicy
        from context_decision import ContextDrivenDecisionController
        from context_integrator import ContextualIntegrator
        from hierarchical_arbitrator import HierarchicalOnlineArbitrator
        from learnable_ssm_policy import LearnableStateSpacePolicy
        from temp_context import TemporaryContextMemory
        from virtual_node_dag import BidirectionalVirtualNodeDAG

        seq = []
        for _ in range(30):
            seq.extend([10, 11, 12, 13, 1, 2])
            seq.extend([20, 21, 22, 23, 1, 2])
        tokens = np.asarray(seq, dtype=np.int32)
        tcm = TemporaryContextMemory(vocab_size=30, assoc_window=5, min_cooc=2).fit_associations(tokens, stride=1)

        tcm.enable_circuit_field(use_gpu=False)
        pol = ClassLevelSequencePolicy(vocab_size=30, n_classes=6, feature_dim=8).fit(tokens)
        dag = BidirectionalVirtualNodeDAG(vocab_size=30, min_pair_count=2).fit_sequence(tokens)
        ci = ContextualIntegrator(n_units=30, vocab_size=30, forward_window=5, min_cooc=2)
        ci.fit_unit_stream(tokens, stride=1)
        ssm = LearnableStateSpacePolicy(30, embed_dim=8, hidden_dim=16, num_layers=2, use_gpu=False)
        ssm.init_params()
        ssm._fitted = True
        tcm.attach_stateful_policy(ssm)
        tcm.attach_context_integrator(ci, None)
        ctrl = ContextDrivenDecisionController(
            pol, dag, tcm, stateful_policy=ssm, context_integrator=ci,
            arbitrator=HierarchicalOnlineArbitrator(),
        )

        def replay(source):
            tcm.reset()
            prefix = [10, 11, 12]
            for sym in prefix:
                tcm.observe(sym)
            tcm.pin_root_context()
            for sym in (20, 21, 20, 21):
                tcm.observe(sym, source=source)
                prefix.append(sym)
            trace = {}
            ctrl.decide_distribution(prefix, None, trace=trace)
            differentiator = tcm.circuit_differentiator().copy()
            override_trace = {}
            ctrl.decide_distribution(
                prefix, None, state_override=ssm.state.copy(),
                vdiff_override=differentiator, trace=override_trace,
            )
            self.assertEqual(trace, override_trace)
            self.assertIn(21, tcm.episodic_cache_probs([20]))
            return trace["ssm"], ssm.state.s.copy(), ssm.state.s2.copy(), differentiator

        external = replay("external")
        generated = replay("self")
        # The recurrent state does not branch on the source label.
        self.assertEqual(external[0], generated[0])
        np.testing.assert_array_equal(external[1], generated[1])
        np.testing.assert_array_equal(external[2], generated[2])
        # Emitting a symbol adapts its differentiator downward relative to hearing it.
        self.assertLess(float(generated[3][21]), float(external[3][21]))

        circuit = tcm.circuit_field
        circuit.V_cap[0, 21] = 0.5
        old_rc = float(circuit.R[21])
        ctrl.learn_rc_step([20, 21], None, actual_target=22, predicted_top=21)
        self.assertLess(float(circuit.R[21]), old_rc)

    def test_information_progress_lookahead_avoids_absorbing_sink(self):
        from class_policy import ClassLevelSequencePolicy
        from context_decision import ContextDrivenDecisionController
        from temp_context import TemporaryContextMemory
        from virtual_node_dag import BidirectionalVirtualNodeDAG

        # Symbol 1 is a high-frequency absorbing sink (1 -> 1 -> 1 -> 1 -> 1),
        # while 1 -> 10 -> 11 -> 12 is an informative continuation.
        seq = []
        for _ in range(60):
            seq.extend([1, 1, 1, 1, 1, 10, 11, 12, 13, 2])
        tokens = np.asarray(seq, dtype=np.int32)
        pol = ClassLevelSequencePolicy(
            vocab_size=20, n_classes=6, n_singletons=2, feature_dim=8, window=3, seed=5,
        ).fit(tokens)
        dag = BidirectionalVirtualNodeDAG(
            vocab_size=20, min_trigger_count=5, min_pair_count=3, min_lift=1.1,
        ).fit_sequence(tokens)
        tcm = TemporaryContextMemory(vocab_size=20, assoc_window=5, min_cooc=2).fit_associations(tokens, stride=1)
        tcm.reset()
        for sym in (10, 11, 1):
            tcm.observe(sym, source="external")

        ctrl = ContextDrivenDecisionController(
            pol, dag, tcm,
            active_inject_weight=0.25,
            bridge_weight=0.15,
            lookahead_depth=2,
            lookahead_beam=4,
            lookahead_pmi_alpha=0.45,
            lookahead_stagnation_weight=0.80,
        )
        slow = pol.update_slow_state(np.zeros(8, dtype=float), 10)
        slow = pol.update_slow_state(slow, 1)
        acts, probs, info = ctrl.decide_with_lookahead([10, 11, 1], slow, k=4, depth=2, beam_width=4)
        self.assertNotEqual(acts[0], 1, f"Lookahead fell into absorbing sink 1: acts={acts}, probs={probs}")
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        trace = {}
        traced_acts, traced_probs, _ = ctrl.decide_with_lookahead(
            [10, 11, 1], slow, k=4, depth=2, beam_width=4, trace=trace,
        )
        self.assertEqual(acts, traced_acts)
        np.testing.assert_array_equal(probs, traced_probs)
        best = trace["lookahead"][0]
        self.assertEqual(tuple(best["path"])[0], acts[0])
        self.assertAlmostEqual(best["score"], best["terms"][0]["utility"] + 0.75 * best["terms"][1]["utility"])

        ctrl.stage_transition_shadow = lambda history, paths: (history, paths)
        for depth in (1, 3):
            baseline, p0, _ = ctrl.decide_with_lookahead([10, 11, 1], slow, k=4, depth=depth)
            shadow_trace = {}
            observed, p1, _ = ctrl.decide_with_lookahead(
                [10, 11, 1], slow, k=4, depth=depth, trace=shadow_trace,
            )
            self.assertEqual(baseline, observed)
            np.testing.assert_array_equal(p0, p1)
            batches = shadow_trace["stage_transition_shadow"]
            self.assertEqual(len(batches), depth)
            for length, (history, paths) in enumerate(batches, 1):
                self.assertEqual(history, [10, 11, 1])
                self.assertTrue(paths)
                self.assertTrue(all(len(path) == length for path in paths))
        prepared_histories = []

        class PreparedShadow:
            def prepare(self, history):
                prepared_histories.append(history)
                return lambda paths: len(paths)

        ctrl.stage_transition_shadow = PreparedShadow()
        prepared_trace = {}
        with_shadow, with_shadow_probs, _ = ctrl.decide_with_lookahead(
            [10, 11, 1], slow, k=4, depth=3, trace=prepared_trace,
        )
        self.assertEqual(with_shadow, baseline)
        np.testing.assert_array_equal(with_shadow_probs, p0)
        self.assertEqual(prepared_histories, [(10, 11, 1)])
        self.assertEqual(len(prepared_trace["stage_transition_shadow"]), 3)
        ctrl.stage_transition_shadow = None

        # A constant endpoint contribution cannot change composition or carry
        # provisional pruning value into the eventual path score.
        ctrl.continuation_value = lambda histories: np.full(len(histories), 2.0)
        baseline, p0, _ = ctrl.decide_with_lookahead(
            [10, 11, 1], slow, k=4, depth=3, beam_width=4, trace=trace,
        )
        score0 = trace["lookahead"][0]["score"]
        ctrl.continuation_prune_weight = 0.5
        ctrl.continuation_final_weight = 0.25
        amended, p1, _ = ctrl.decide_with_lookahead(
            [10, 11, 1], slow, k=4, depth=3, beam_width=4, trace=trace,
        )
        self.assertEqual(baseline, amended)
        np.testing.assert_allclose(p0, p1)
        self.assertAlmostEqual(trace["lookahead"][0]["score"], score0 + 0.5)
        self.assertEqual([x["depth"] for x in trace["continuation_beams"]], [2, 3])

    def test_stage_tree_root_slots_persist_after_state_drift(self):
        from class_policy import ClassLevelSequencePolicy
        from compression_tree import HierarchicalStageTree, LearnedDrillDownPolicy, SelfDiscoveredRoleExtractor
        from context_decision import ContextDrivenDecisionController
        from sequence_stage import HierarchicalSequenceStageModel
        from temp_context import TemporaryContextMemory
        from virtual_node_dag import BidirectionalVirtualNodeDAG

        seq = []
        for _ in range(40):
            seq.extend([10, 11, 12, 13, 14, 1, 2])
            seq.extend([20, 21, 22, 23, 24, 1, 2])
        tokens = np.asarray(seq, dtype=np.int32)
        pol = ClassLevelSequencePolicy(
            vocab_size=30, n_classes=6, n_singletons=2, feature_dim=8, window=3, seed=7,
        ).fit(tokens)
        dag = BidirectionalVirtualNodeDAG(
            vocab_size=30, min_trigger_count=5, min_pair_count=3, min_lift=1.2,
        ).fit_sequence(tokens)
        tcm = TemporaryContextMemory(vocab_size=30, assoc_window=6, min_cooc=2).fit_associations(tokens, stride=1)

        stage_model = HierarchicalSequenceStageModel(
            vocab_size=30, feature_dim=8, window=3, n_regimes=4,
            min_dwell=4, hysteresis=1, ctx_len=3, chunk_len=60, seed=7,
        ).fit(tokens)
        prompt = np.asarray([10, 11, 12, 13, 14, 1, 2, 10, 11, 12, 13, 14], dtype=np.int32)
        chain, _obs, _h = stage_model.compress_to_stage_chain(prompt)
        surp = stage_model._compute_local_surprises(prompt)
        role_ext = SelfDiscoveredRoleExtractor(n_roles=3).fit_from_spans(
            [(prompt[st.start : st.end + 1], surp[st.start : st.end + 1], st.mean_state) for st in chain],
            stage_model.feature_map.embeddings_, stage_model.feature_map.salience_,
        )
        tree = HierarchicalStageTree.build_from_stage_chain(
            chain, prompt, surp,
            stage_model.feature_map.embeddings_, stage_model.feature_map.salience_,
            role_ext, branch_factor=3,
        )
        ctrl = ContextDrivenDecisionController(
            pol, dag, tcm, stage_tree=tree, drill_policy=LearnedDrillDownPolicy(step_cost=0.01),
        )
        self.assertIsNotNone(ctrl._anchor_state)
        self.assertTrue(len(ctrl._tree_root_slots) > 0)
        self.assertGreater(float(tcm._root_field.max()), 0.0)
        # Even if slow_state drifts to opposite vector, root slots remain active
        strengths, _ = ctrl._collect_active_node_strengths(-ctrl._anchor_state)
        self.assertTrue(any(sym in strengths for sym in ctrl._tree_root_slots))


if __name__ == "__main__":
    unittest.main()
