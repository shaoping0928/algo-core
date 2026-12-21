from __future__ import annotations

import unittest
import numpy as np

from core.arch.peer_knowledge import (
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    PeerPrediction,
    StandaloneRuleKB,
)


class TestPeerKnowledge(unittest.TestCase):
    def test_joint_support_counts_each_observation_once_in_both_orders(self) -> None:
        def rows(counts, reverse):
            feats, targets = [], []
            for (a, b), n in zip(((0, 0), (0, 1), (1, 0), (1, 1)), counts):
                feats.extend([{"b": b, "a": a} if reverse else {"a": a, "b": b}] * n)
                targets.extend([a ^ b] * n)
            return feats, targets

        for reverse in (True, False):
            kb = StandaloneRuleKB(2)
            rules = kb.discover_recursive_compositions(
                *rows((2, 10, 10, 10), reverse), *rows((5, 10, 10, 10), reverse),
                min_train_support=4,
            )
            self.assertEqual(len(rules), 3)
            for rule in rules:
                self.assertNotEqual(rule.conditions, (("a", 0), ("b", 0)))
                self.assertEqual(rule.support, 10)
                self.assertEqual(rule.validated_support, 10)
                self.assertEqual(len(rule.parent_ids), 2)

    def test_specialization_competes_with_strongest_parent_even_outside_budget(self) -> None:
        for feats in ({"a": 1, "b": 1}, {"b": 1, "a": 1}):
            kb = StandaloneRuleKB(2)
            kb.add_or_update_rule((("a", 1),), {0: 20, 1: 10}, validated_precision=0.6)
            kb.add_or_update_rule((("b", 1),), {1: 100}, validated_precision=1.0)
            # The weaker parent alone can propose a child. The stronger parent
            # already predicts these rows better, so the child should not win.
            rules = kb.discover_recursive_compositions(
                [feats] * 8, [1] * 8, [feats] * 9, [1] * 9, max_parents=1,
            )
            self.assertEqual(rules, [])

    def test_rank_calibration_survives_json_without_current_episode(self) -> None:
        system = ModularPeerSystem(num_classes=2)
        mem = system.episode_memory
        keys = [("specific", 1), ("general", 1)]
        mem.record(keys[1:], 1, episodic=False, long_term=True)
        mem.record([("transient",)], 0, episodic=True)
        prior = np.array([0.6, 0.4])
        pred = mem.predict(keys, prior_probs=prior)
        for _ in range(10):
            mem.update_feedback(pred, 0)
        before = mem.predict(keys, prior_probs=prior)
        other = ModularPeerSystem.from_knowledge_json(system.export_knowledge_json())
        after = other.episode_memory.predict(keys, prior_probs=prior)
        np.testing.assert_allclose(after.probs, before.probs)
        self.assertEqual(after.evidence_strength, before.evidence_strength)
        self.assertFalse(other.episode_memory.predict([("transient",)]).has_evidence)
        legacy = mem.to_dict()
        legacy.pop("rank_stats")
        self.assertTrue(EpisodeMemory.from_dict(legacy).predict(keys).has_evidence)

    def test_standalone_discovery_preservation_and_zero_ce_immunity(self) -> None:
        kb = StandaloneRuleKB(num_classes=5)
        # Depth-1 pattern: f0=1 -> y=1 (80% general), exception (f0=1 & f1=1) -> y=4 (100%)
        # Plus pure zero-CE pattern: f0=2 -> y=2 (100%)
        tr_f, tr_y = [], []
        va_f, va_y = [], []
        for i in range(100):
            if i % 2 == 0:
                f1 = 1 if (i % 10 == 0) else 0
                y = 4 if f1 == 1 else 1
                feats = {"f0": 1, "f1": f1}
            else:
                feats = {"f0": 2, "f1": i % 3}
                y = 2
            if i < 70:
                tr_f.append(feats)
                tr_y.append(y)
            else:
                va_f.append(feats)
                va_y.append(y)

        d1 = kb.discover_depth1(tr_f, tr_y, va_f, va_y, min_train_support=5, min_val_support=3)
        self.assertGreaterEqual(len(d1), 2)

        # Rule (f0=2 -> y=2) has zero counterexamples and must be immune to pruning
        r_pure = [r for r in d1 if r.conditions == (("f0", 2),)][0]
        self.assertEqual(r_pure.counterexamples, 0)
        kb_copy = StandaloneRuleKB.from_dict(kb.to_dict())
        kb_copy.prune_refuted(min_counterexamples=1, max_precision=1.01)
        self.assertTrue(kb_copy.rules[r_pure.rule_id].active)

        # Internalize Depth-1 rules while preserving ALL of them, then recursively compose Depth-2!
        sys_mod = ModularPeerSystem(num_classes=5, rule_kb=kb)
        active_before = len(kb.active_rules())
        info = sys_mod.internalize_and_preserve(lambda rk: {"compiled": len(rk.active_rules())})
        self.assertEqual(info["preserved_active_rules"], active_before)
        self.assertTrue(all(r.internalized_count == 1 and r.active for r in kb.active_rules()))

        # Recursive Depth-2 composition on top of internalized Depth-1 rules!
        d2 = kb.discover_recursive_compositions(
            tr_f, tr_y, va_f, va_y,
            source_depth=1,
            min_train_support=4,
            min_val_support=2,
            min_precision=0.80,
            min_parent_prec_gain=0.05,
        )
        self.assertTrue(any(r.conditions == (("f0", 1), ("f1", 1)) and r.mode_target == 4 for r in d2))

        # Verify specificity override: (f0=1, f1=1) predicts 4, while (f0=1, f1=0) still predicts 1!
        p_exc = kb.predict({"f0": 1, "f1": 1})
        p_gen = kb.predict({"f0": 1, "f1": 0})
        self.assertEqual(p_exc.top1, 4)
        self.assertEqual(p_gen.top1, 1)
        self.assertEqual(p_exc.detail["top_rule_depth"], 2)

    def test_conflict_arbitration_beats_legacy_nn_entropy_gate(self) -> None:
        arb = PeerEvidenceArbiter(ema_decay=0.85)
        # Overconfident WRONG neural net (P=0.98 on class 0, entropy ~ 0.11 < threshold 0.5!)
        nn_wrong = np.array([0.98, 0.005, 0.005, 0.005, 0.005], dtype=np.float64)
        # Verified explicit rule pointing to true class 3 (precision 0.95, support 30)
        rule_right = np.array([0.01, 0.01, 0.01, 0.96, 0.01], dtype=np.float64)

        # Legacy g(H_NN) gate completely mutes the rule because H_NN < 0.5!
        p_legacy = PeerEvidenceArbiter.legacy_nn_entropy_gate(
            nn_wrong, rule_right, entropy_threshold=0.5, entropy_scale=1.5,
        )
        self.assertEqual(int(np.argmax(p_legacy)), 0)  # Legacy stays wrong!

        # New PeerEvidenceArbiter: feeds real feedback and rapidly shifts conflict authority to rule_kb
        hits_new = 0
        for step in range(12):
            preds = [
                PeerPrediction("neural", nn_wrong, has_evidence=True, evidence_strength=arb.credibility("neural")),
                PeerPrediction("rule_kb", rule_right, has_evidence=True, evidence_strength=0.90, support_count=30),
            ]
            p_new, trace = arb.arbitrate(preds)
            self.assertTrue(trace["conflict"])
            if int(np.argmax(p_new)) == 3:
                hits_new += 1
            arb.update_feedback(preds, true_target=3)
        self.assertGreaterEqual(hits_new, 11)
        wr, n_conf = arb.conflict_win_rate("rule_kb", "neural")
        self.assertGreater(wr, 0.85)
        self.assertGreater(n_conf, 3.0)

        # Reverse direction: if neural is right and a noisy rule is wrong, arbiter chooses neural!
        arb2 = PeerEvidenceArbiter(ema_decay=0.85)
        nn_right = np.array([0.85, 0.05, 0.05, 0.03, 0.02], dtype=np.float64)
        rule_noisy = np.array([0.10, 0.60, 0.10, 0.10, 0.10], dtype=np.float64)
        hits_nn = 0
        for step in range(12):
            preds = [
                PeerPrediction("neural", nn_right, has_evidence=True, evidence_strength=arb2.credibility("neural")),
                PeerPrediction("rule_kb", rule_noisy, has_evidence=True, evidence_strength=0.35, support_count=5),
            ]
            p_out, _ = arb2.arbitrate(preds)
            if int(np.argmax(p_out)) == 0:
                hits_nn += 1
            arb2.update_feedback(preds, true_target=0)
        self.assertGreaterEqual(hits_nn, 11)

    def test_serialization_and_swap_neural_backend(self) -> None:
        sys_a = ModularPeerSystem(num_classes=6)
        sys_a.rule_kb.add_or_update_rule(
            (("k", 3),), {5: 20}, validated_precision=0.95, validated_support=10, validated_gain_vs_prior=1.2,
        )
        sys_a.episode_memory.record([("ctx", 7)], target=4, episodic=False, long_term=True)
        sys_a.episode_memory.record([("ctx", 7)], target=4, episodic=False, long_term=True)

        # Export strictly independent knowledge (zero neural params!) and reload
        blob = sys_a.export_knowledge_json()
        sys_b = ModularPeerSystem.from_knowledge_json(blob)

        # Works with NN completely OFF
        p_off, _, _ = sys_b.predict({"k": 3}, neural_probs=None)
        self.assertEqual(int(np.argmax(p_off)), 5)

        # Works with a fresh untrained/uniform NN swapped in
        uniform_nn = np.full(6, 1.0 / 6.0)
        p_swap, _, _ = sys_b.predict({"k": 3}, neural_probs=uniform_nn)
        self.assertEqual(int(np.argmax(p_swap)), 5)

        # Long-term episode memory also survived serialization intact
        p_ep, _, _ = sys_b.predict({}, neural_probs=uniform_nn, episode_keys=[("ctx", 7)])
        self.assertEqual(int(np.argmax(p_ep)), 4)

    def test_ambiguous_parent_splitting_solves_xor_and_preserves_calibration(self) -> None:
        # Pure XOR: neither x0 nor x1 alone has >50% marginal precision!
        kb = StandaloneRuleKB(num_classes=2, alpha=0.5)
        tr_f, tr_y, va_f, va_y = [], [], [], []
        for i in range(160):
            x0 = (i // 2) % 2
            x1 = i % 2
            y = x0 ^ x1
            if i < 120:
                tr_f.append({"x0": x0, "x1": x1})
                tr_y.append(y)
            else:
                va_f.append({"x0": x0, "x1": x1})
                va_y.append(y)

        d1 = kb.discover_depth1(tr_f, tr_y, va_f, va_y, min_train_support=5, min_val_support=2, min_precision=0.60)
        self.assertEqual(len(d1), 0)  # Marginal XOR passes zero Depth-1 rules

        # Ambiguous-seed splitting automatically discovers all 4 exact Depth-2 XOR rules!
        d2 = kb.discover_recursive_compositions(
            tr_f, tr_y, va_f, va_y,
            source_depth=1, min_train_support=5, min_val_support=2,
            min_precision=0.90, min_parent_prec_gain=0.10, include_ambiguous_seeds=True,
        )
        self.assertEqual(len(d2), 4)
        for x0 in (0, 1):
            for x1 in (0, 1):
                pr = kb.predict({"x0": x0, "x1": x1})
                self.assertTrue(pr.has_evidence)
                self.assertEqual(pr.top1, x0 ^ x1)

    def test_input_adapter_contract_zero_logits_and_bic_noise_rejection(self) -> None:
        from core.arch.input_adapter import NeuralTextFeatureAdapter, RawSurfaceTextAdapter, TextAdapterConfig
        from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig

        # Build a tiny neural encoder strictly wrapped inside NeuralTextFeatureAdapter
        cfg = MemoryTreeQKVConfig(dim=16, num_heads=2, num_hops=1, max_segment_len=8, seed=7)
        enc = MemoryTreeQKV(vocab_size=12, config=cfg)
        adapter = NeuralTextFeatureAdapter(enc, TextAdapterConfig(k_state=4, k_mem=4, k_prev_seg=4, seed=7))
        docs = [np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 6], dtype=np.int32) for _ in range(6)]
        stats = adapter.fit_unsupervised(docs)
        self.assertEqual(stats["k_state"], 4)
        feats, tgts, eks = adapter.extract_document(docs[0])
        self.assertEqual(len(feats), len(tgts))
        # Strict architectural contract: adapter emits ONLY discrete int perceptual features, NEVER logits/probs!
        for f in feats:
            self.assertNotIn("probs", f)
            self.assertNotIn("logits", f)
            self.assertIn("p_state", f)
            self.assertTrue(all(isinstance(v, int) for v in f.values()))

        # RawSurfaceTextAdapter emits zero neural features
        raw_ad = RawSurfaceTextAdapter()
        rf, rt, _ = raw_ad.extract_document(docs[0])
        self.assertEqual(len(rf), len(rt))
        self.assertNotIn("p_state", rf[0])

    def test_neural_perceptual_encoder_plugs_into_unified_build_search_system(self) -> None:
        from core.arch import SystemConfig, build_search_system, connect_world
        from core.arch.input_adapter import NeuralPerceptualEncoder
        from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig
        from core.legacy.env.text_corpus_env import TextCorpusSeqEnv

        toks = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 5] * 20, dtype=np.int32)
        enc_nn = MemoryTreeQKV(vocab_size=8, config=MemoryTreeQKVConfig(dim=16, num_heads=2, num_hops=1, max_segment_len=8, seed=3))
        percept_enc = NeuralPerceptualEncoder(enc_nn, vocab_size=8, ctx_len=4, proj_dim=4, obs_is_normalized=True, append_raw_tail=1)
        fit_stats = percept_enc.fit_unsupervised([toks[:40]])
        self.assertEqual(fit_stats["proj_dim"], 4)
        self.assertEqual(percept_enc.dim, 6)

        def env_factory(seed: int):
            return connect_world(TextCorpusSeqEnv(toks, vocab_size=6, seed=seed, ctx_len=4, cap=12), action_space=tuple(range(6)))

        cfg = SystemConfig(rounds=1, steps_per_round=24, max_episode_steps=12, horizon=1, max_history=1, seed=5)
        sys_u = build_search_system(env_factory, cfg, encoder=percept_enc, value_aggregation="path")
        self.assertIs(sys_u.encoder, percept_enc)
        sys_u.run()
        ev = sys_u.evaluate(worlds=2, seed_base=101)
        self.assertGreater(ev["mean_steps"], 0.0)

    def test_outcome_gate_uses_only_non_gate_rows_then_refits_for_deployment(self) -> None:
        from dataclasses import replace
        from core.arch.reference import RidgeWorldModel
        from core.arch.types import Signal, State, StateTransition

        n = 400
        gate = np.random.default_rng(17).permutation(n)[int(0.8 * n):]
        rows = []
        for i in range(n):
            a, b, action = i % 2, (i // 2) % 2, (i // 4) % 2
            win = float(action == (a ^ b))
            # A feature useful exclusively on gate rows makes an in-sample
            # baseline spuriously strong and must not enter the discretizer.
            s = State([a, b, win if i in gate else 0.0])
            rows.append(StateTransition(s, action, s, Signal(dopamine=win), episode=i))
        replay = rows + [replace(rows[i]) for i in gate]
        model = RidgeWorldModel(3, (0, 1), outcomes=True, outcome_rule_kb=True)
        model.fit(replay)
        head = model._outcome_kb
        self.assertIsNotNone(head)
        self.assertNotIn(2, [j for j, _, _ in head._col_specs])
        self.assertLess(head.val_mse_blended, head.val_mse_ridge)

        baseline = RidgeWorldModel(3, (0, 1), outcomes=True)
        states = np.stack([rows[i].state.as_array() for i in gate])
        actions = np.array([rows[i].action for i in gate])
        actual = np.array([rows[i].signal.dopamine for i in gate])

        def ridge_mse(fit_rows):
            baseline.fit(fit_rows)
            pred, _ = baseline.predict_signal_batch(states, actions)
            return float(np.mean((np.clip(pred, 0., 1.) - actual) ** 2))

        honest = ridge_mse([r for i, r in enumerate(rows) if i not in gate])
        self.assertAlmostEqual(head.val_mse_ridge, honest)
        self.assertLess(ridge_mse(replay), honest)
        np.testing.assert_array_equal(model.signal_weights, baseline.signal_weights)
        self.assertIsNone(baseline._outcome_kb)

    def test_outcome_rule_kb_inside_unified_build_search_system_solves_xor(self) -> None:
        from core.arch import SystemConfig, build_search_system, connect_world

        class XorWorld:
            action_space = (0, 1)

            def __init__(self, seed: int = 0) -> None:
                self.rng = np.random.RandomState(seed & 0xFFFFFFFF)
                self._s = np.zeros(2, dtype=np.float32)
                self._y = 0
                self._ok = False
                self.reset()

            def reset(self):
                a, b = int(self.rng.randint(0, 2)), int(self.rng.randint(0, 2))
                self._s = np.array([float(a), float(b)], dtype=np.float32)
                self._y = a ^ b
                self._ok = False
                return self._s.copy()

            def obs(self):
                return self._s.copy()

            def feedback(self):
                return {"dopamine": 1.0 if self._ok else 0.0, "pain": 0.0 if self._ok else 1.0}

            def step(self, action: int):
                self._ok = (int(action) == self._y)
                return self._s.copy(), (1.0 if self._ok else 0.0), True

        def fac(seed: int):
            return connect_world(XorWorld(seed), action_space=(0, 1))

        cfg = SystemConfig(rounds=3, steps_per_round=120, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=7)
        sys_kb = build_search_system(fac, cfg, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=True)
        sys_kb.run()
        ev = sys_kb.evaluate(worlds=60, seed_base=900)
        self.assertGreaterEqual(ev["mean_return"], 0.95)


if __name__ == "__main__":
    unittest.main()
