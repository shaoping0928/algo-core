"""Tests for the Neuro-Symbolic Semantic Feature Bridge (MemoryTreeQKV -> Rule Discovery)."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.context_feature_library import (
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureContentGate,
    FeatureProfiler,
)
from core.arch.feature_factors import FeatureFactorConfig, SparseFeatureFactorHead
from core.arch.feature_proposal import FeatureProposalConfig, FeatureProposalEngine
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig
from core.arch.semantic_feature_bridge import SemanticBridgeConfig, SemanticSignalBridge


class TestSemanticFeatureBridge(unittest.TestCase):
    def _build_small_model(self) -> MemoryTreeQKV:
        cfg = MemoryTreeQKVConfig(
            dim=16, num_heads=2, num_hops=2, max_segment_len=6,
            boundary_ids=(9,), chunk_size=6, enable_prev_link=True,
            enable_local_attn=True, include_prev_leaves=True,
            deep_local_layers=True, section_size=2, enable_pointer=False,
            dtype="float32", seed=17,
        )
        return MemoryTreeQKV(vocab_size=12, config=cfg)

    def test_extract_and_quantize_strictly_causal(self):
        m = self._build_small_model()
        fit_docs = [
            [1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 1, 2, 9, 3, 4, 5],
            [6, 7, 8, 9, 1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 2, 3],
            [2, 4, 6, 9, 1, 3, 5, 9, 7, 2, 4, 9, 8, 6, 1, 2],
        ]
        bridge = SemanticSignalBridge(SemanticBridgeConfig(
            n_state_concepts=6, n_topic_concepts=4, n_memory_concepts=4,
            n_scalar_regimes=4, seed=7,
        ))
        vocab = [f"t{i}" for i in range(12)]
        bridge.fit(m, fit_docs, vocab=vocab)
        self.assertTrue(bridge.is_fitted)

        doc = [1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 1, 2, 9, 3, 4, 5]
        raw_a = m.extract_document_signals(doc)
        log_a, sig_a = bridge.transform_document(m, doc)

        # Mutate future tokens strictly after position 10
        doc_mut = list(doc)
        doc_mut[11] = 10
        doc_mut[12] = 11
        doc_mut[13] = 8
        raw_b = m.extract_document_signals(doc_mut)
        log_b, sig_b = bridge.transform_document(m, doc_mut)

        # Every position <= 10 (whose next target is <= 11? Wait: position 10 predicts token 11,
        # its causal inputs are tokens 0..10 ONLY!) must be bit-identical!
        cut = 11  # positions 0..10 depend strictly on tokens 0..10
        for key in ("s_final", "prev_passage", "retrieved_mem", "base_entropy", "tree_shift", "abstain_mass"):
            self.assertTrue(
                np.allclose(raw_a[key][:cut], raw_b[key][:cut], atol=1e-6),
                f"Future leakage detected in raw signal {key}",
            )
        self.assertTrue(np.allclose(log_a[:cut], log_b[:cut], atol=1e-6))
        for name in sig_a:
            self.assertTrue(
                np.array_equal(sig_a[name][:cut], sig_b[name][:cut]),
                f"Future leakage detected in quantized concept signal {name}",
            )

    def test_pack_documents_stream_masks_doc_start_transitions(self):
        m = self._build_small_model()
        docs = [
            np.array([1, 2, 3, 9, 4, 5, 6], dtype=np.int64),
            np.array([7, 8, 0, 2, 9, 3, 4], dtype=np.int64),
            np.array([5, 6, 7, 8, 9, 1, 2], dtype=np.int64),
        ]
        bridge = SemanticSignalBridge(SemanticBridgeConfig(
            n_state_concepts=4, n_topic_concepts=4, n_memory_concepts=4, seed=7,
        )).fit(m, docs, record_examples=False)
        stream, base_lo, sigs, targets = bridge.pack_documents_stream(m, docs, return_targets=True)
        expected_valid = sum(int(np.count_nonzero(d[1:] > 0)) for d in docs)
        # Raw stream[1:] would over-count 2 cross-doc "0 -> doc_start" transitions!
        self.assertEqual(int(np.count_nonzero(stream[1:] > 0)), expected_valid + 2)
        # Masked targets strictly match exact per-document valid positions (0 cross-doc transitions!)
        self.assertEqual(int(np.count_nonzero(targets > 0)), expected_valid)
        self.assertEqual(len(targets), len(base_lo))

        lib = ContextFeatureLibrary(vocab_size=12)
        engine = FeatureProposalEngine(lib, FeatureProfiler(lib, list(range(12))))
        raw, _, *_ = engine._precompute_base(stream, stream, base_lo, base_lo)
        train, val, *_ = engine._precompute_base(
            stream, stream, base_lo, base_lo, train_targets=targets, val_targets=targets,
        )
        np.testing.assert_array_equal(train, np.flatnonzero(targets))
        np.testing.assert_array_equal(val, train)
        np.testing.assert_array_equal(np.setdiff1d(raw, train), [7, 15])
        self.assertIn(10, train)  # The 0 inside the second document still predicts 2.

    def test_masked_scores_match_explicit_row_removal_for_signals_and_pairs(self):
        def signals(stream):
            return {"a": stream[:-1] % 2, "b": stream[:-1] // 2}

        tr = np.array([1, 2, 3, 0, 1, 2, 3, 0, 3, 2, 1, 2])
        va = np.array([3, 0, 2, 3, 0, 1, 2, 1])
        ft, vt = tr[1:].copy(), va[1:].copy()
        ft[[3, 7]] = 0
        vt[1] = 0
        # Compact reference streams carry only valid targets and the matching
        # precomputed signals. Their first tokens identify the split.
        compact_tr, compact_va = np.r_[1, ft[ft > 0]], np.r_[2, vt[vt > 0]]

        def compact_signals(stream):
            original, y = (tr, ft) if stream[0] == 1 else (va, vt)
            return {name: values[y > 0] for name, values in signals(original).items()}

        for conditional in (False, True):
            with self.subTest(conditional=conditional):
                lib = ContextFeatureLibrary(vocab_size=4)
                profiler = FeatureProfiler(lib, list(range(4)), signal_provider=signals)
                engine = FeatureProposalEngine(lib, profiler, config=FeatureProposalConfig(
                    include_surface_primitives=False, external_signals=(("a", 2), ("b", 2)),
                ))
                ref = FeatureProposalEngine(lib, FeatureProfiler(
                    lib, list(range(4)), signal_provider=compact_signals,
                ))
                params, ref_params = {}, {}
                if conditional:
                    for name, y in (("base_train_logits", ft), ("base_val_logits", vt)):
                        logits = np.zeros((len(y), 4), dtype=np.float32)
                        logits[y == 0] = np.nan
                        params[name] = logits
                        ref_params[name] = logits[y > 0]
                params.update(train_targets=ft, val_targets=vt)
                prims = engine.propose_primitives(tr, va, **params)
                for p in prims:
                    p.node.status = "active"
                pairs = engine.propose_compositions(lib.active_nodes(), tr, va, **params)
                self.assertEqual(len(pairs), 1)
                for p in prims + pairs:
                    expected = ref._score(p.node, compact_tr, compact_va, **ref_params)
                    self.assertAlmostEqual(p.raw_discovery_score, expected)
                    self.assertAlmostEqual(engine._score(p.node, tr, va, **params), expected)

    def test_masked_rows_do_not_create_artificial_partitions(self):
        stream = np.asarray([1, 2, 1, 2, 1, 2, 1, 2, 1])
        targets = stream[1:].copy()
        targets[4:] = 0
        lib = ContextFeatureLibrary(vocab_size=3)
        profiler = FeatureProfiler(lib, list(range(3)), signal_provider=lambda _: {
            "a": [0, 1, 0, 1, 0, 1, 0, 1],
            "b": [0, 1, 0, 1, 1, 0, 1, 0],
            "c": [0, 0, 0, 0, 1, 1, 1, 1],
        })
        engine = FeatureProposalEngine(lib, profiler, config=FeatureProposalConfig(
            include_surface_primitives=False, external_signals=(("a", 2), ("b", 2), ("c", 2)),
            pre_content_gate=FeatureContentGate(), dedup_nmi=0.95,
        ))
        with self.assertRaisesRegex(ValueError, "targets"):
            engine.propose_primitives(stream, stream, val_targets=targets[:-1])
        self.assertFalse(engine.history)
        props = engine.propose_primitives(stream, stream, train_targets=targets)
        self.assertEqual({p.feature_id: p.rejection_reason for p in props}, {
            "sig_a": None, "sig_b": "redundant_partition", "sig_c": "low_bucket_entropy",
        })

    def test_probe_arms_forward_mask_to_discovery_and_composition(self):
        from unittest.mock import patch
        from probes.neuro_symbolic_rule_bridge_probe import _run_rule_arm
        from probes.neuro_symbolic_v2_closed_loop_probe import _run_gpu_arm

        stream = np.repeat(np.tile([1, 2, 3], 8), 4)
        stream[::12] = 0
        targets = stream[1:].copy()
        targets[::12] = 0
        logits = np.zeros((len(targets), 5), dtype=np.float32)
        logits[targets == 0] = np.nan
        cfg = FeatureProposalConfig(
            include_surface_primitives=False, external_signals=(("a", 2), ("b", 2)),
        )

        def signals(x):
            return {"a": x[:-1] == 1, "b": x[:-1] == 2}

        original = FeatureProposalEngine._score

        def record(engine, node, *args, **kwargs):
            scores[node.kind] = original(engine, node, *args, **kwargs)
            return scores[node.kind]

        for arm in (_run_rule_arm, _run_gpu_arm):
            scores = {}
            with self.subTest(arm=arm.__name__), patch.object(FeatureProposalEngine, "_score", record):
                arm("tiny", list("01234"), (), stream, logits, stream, logits, stream, logits,
                    signals, cfg, fit_targets=targets, val1_targets=targets, val2_targets=targets)
                self.assertEqual(set(scores), {"external_signal", "pair_compose"})
                self.assertTrue(all(np.isfinite(score) for score in scores.values()))

    def test_neuro_symbolic_rule_proposal_composition_and_factor_fit(self):
        # Train tiny model briefly on two-regime synthetic docs so its hidden states separate regimes
        m = self._build_small_model()
        vocab = [f"t{i}" for i in range(12)]
        rng = np.random.default_rng(23)
        docs = []
        for _ in range(40):
            if rng.random() < 0.5:
                # Regime A: starts with 1,2 -> after 5 comes 6
                docs.append([1, 2, 3, 9, 4, 5, 6, 9, 4, 5, 6, 9, 1, 2, 5, 6])
            else:
                # Regime B: starts with 7,8 -> after 5 comes 10
                docs.append([7, 8, 3, 9, 4, 5, 10, 9, 4, 5, 10, 9, 7, 8, 5, 10])

        m.fit_documents(docs[:20], epochs=3, docs_per_step=10, seed=5, cosine_lr=False)

        bridge = SemanticSignalBridge(SemanticBridgeConfig(
            n_state_concepts=8, n_topic_concepts=4, n_memory_concepts=4,
            n_scalar_regimes=4, seed=11,
        ))
        bridge.fit(m, docs[:20], vocab=vocab)

        tr_stream, tr_logits, tr_sigs, tr_targets = bridge.pack_documents_stream(m, docs[:20], return_targets=True)
        va_stream, va_logits, va_sigs, va_targets = bridge.pack_documents_stream(m, docs[20:30], return_targets=True)
        te_stream, te_logits, te_sigs = bridge.pack_documents_stream(m, docs[30:])

        provider = bridge.make_live_provider(
            m, precomputed=[(tr_stream, tr_sigs), (va_stream, va_sigs), (te_stream, te_sigs)],
        )
        lib = ContextFeatureLibrary(vocab_size=len(vocab), min_validations=1, promotion_gain=0.0)
        profiler = FeatureProfiler(lib, vocab, boundary_ids=(9,), signal_provider=provider)
        engine = FeatureProposalEngine(
            lib, profiler,
            config=FeatureProposalConfig(
                max_offset=4,
                max_primitive_proposals=4,
                max_compositions=2,
                external_signals=bridge.signal_specs(),
                external_signal_lags=(0, 1),
                pre_content_gate=FeatureContentGate(min_normalized_entropy=0.1, max_top_bucket_share=0.95),
                dedup_nmi=0.95,
            ),
        )
        proposals = engine.propose_primitives(
            tr_stream, va_stream, base_train_logits=tr_logits, base_val_logits=va_logits,
            train_targets=tr_targets, val_targets=va_targets,
        )
        selected = [p for p in proposals if p.selected and p.node is not None]
        self.assertGreater(len(selected), 0)
        # Verify external_signal candidates were scored and at least one exists in proposals
        ext_props = [p for p in proposals if p.kind == "external_signal"]
        self.assertGreater(len(ext_props), 0)

        # Fit factor heads on selected candidates & verify valid probabilities on held-out test
        for p in selected:
            node = p.node
            assert node is not None
            bc = profiler.bucket_count(node)
            b_tr = profiler.buckets(tr_stream, node)
            b_va = profiler.buckets(va_stream, node)
            head = SparseFeatureFactorHead(
                len(vocab), bc, FeatureFactorConfig(epochs=2, support_shrinkage=2.0, seed=3),
            )
            head.fit(tr_logits, b_tr, tr_targets)
            va_after = head.apply_logits(va_logits, b_va)
            self.assertEqual(va_after.shape, va_logits.shape)
            self.assertTrue(np.all(np.isfinite(va_after)))
            # Mark active so we can also test cross-composition with pair_compose!
            node.status = "active"

        comps = engine.propose_compositions(
            lib.active_nodes(), tr_stream, va_stream,
            base_train_logits=tr_logits, base_val_logits=va_logits,
            train_targets=tr_targets, val_targets=va_targets,
        )
        self.assertTrue(any(c.node is not None for c in comps))

        # Live provider also works on a brand-new unseen document (cache miss fallback)
        unseen_doc = np.array([1, 2, 3, 9, 4, 5, 6, 9, 1, 2], dtype=np.int64)
        ext_node = ContextFeatureNode(
            "test_live_state", "external_signal",
            {"signal_name": "sem_state", "num_buckets": 8, "lag": 0}, level=2,
        )
        b_live = profiler.buckets(unseen_doc, ext_node)
        self.assertEqual(len(b_live), len(unseen_doc) - 1)
        self.assertTrue(np.all((b_live >= 0) & (b_live <= 8)))

    def test_feature_factors_gpu_exact_cpu_parity(self):
        from core.arch.feature_factors import joint_fit_factors
        from core.arch.feature_factors_gpu import get_feature_factor_gpu_trainer

        if get_feature_factor_gpu_trainer() is None:
            self.skipTest("OpenCL GPU not available")

        rng = np.random.default_rng(19)
        n, v = 1024, 64
        base = rng.normal(0.0, 1.0, (n, v)).astype(np.float32)
        targets = rng.integers(1, v, size=n, dtype=np.int64)
        b1 = rng.integers(0, 12, size=n, dtype=np.int64)
        b2 = rng.integers(0, 24, size=n, dtype=np.int64)

        # Single head parity with Poisson EB support shrinkage
        h_cpu = SparseFeatureFactorHead(
            v, 12, FeatureFactorConfig(lr=0.05, epochs=2, batch_size=256, seed=5, support_shrinkage=3.0, use_gpu=False),
        ).fit(base, b1, targets)
        h_gpu = SparseFeatureFactorHead(
            v, 12, FeatureFactorConfig(lr=0.05, epochs=2, batch_size=256, seed=5, support_shrinkage=3.0, use_gpu=True),
        ).fit(base, b1, targets)
        self.assertLess(float(np.max(np.abs(h_cpu.W - h_gpu.W))), 1e-5)

        # Joint multi-factor parity with Poisson EB support shrinkage
        j_cpu = [
            SparseFeatureFactorHead(v, k, FeatureFactorConfig(lr=0.05, epochs=2, batch_size=256, seed=5, support_shrinkage=3.0, use_gpu=False))
            for k in (12, 24)
        ]
        j_gpu = [
            SparseFeatureFactorHead(v, k, FeatureFactorConfig(lr=0.05, epochs=2, batch_size=256, seed=5, support_shrinkage=3.0, use_gpu=True))
            for k in (12, 24)
        ]
        joint_fit_factors(base, j_cpu, [b1, b2], targets, config=j_cpu[0].config)
        joint_fit_factors(base, j_gpu, [b1, b2], targets, config=j_gpu[0].config)
        for a, b in zip(j_cpu, j_gpu):
            self.assertLess(float(np.max(np.abs(a.W - b.W))), 1e-5)

    def test_residual_guided_concept_split_and_entropy_gate(self):
        from core.arch.feature_factors import apply_gated_factors, tune_entropy_gate

        m = self._build_small_model()
        vocab = [f"t{i}" for i in range(12)]
        rng = np.random.default_rng(31)
        fit_docs = [rng.integers(1, 11, size=24).tolist() for _ in range(30)]

        bridge = SemanticSignalBridge(SemanticBridgeConfig(
            n_state_concepts=10, n_topic_concepts=6, n_memory_concepts=6,
            n_scalar_regimes=4, residual_guided_split=True, min_split_count=20, seed=7,
        ))
        bridge.fit(m, fit_docs, vocab=vocab)
        self.assertTrue(bridge.is_fitted)
        self.assertGreater(len(bridge.split_trace.get("sem_state", [])), 0)
        self.assertLessEqual(bridge.state_centers.shape[0], 10)

        # Verify strict causality after residual-guided splitting!
        doc = fit_docs[0]
        _, sig_a = bridge.transform_document(m, doc)
        doc_mut = list(doc)
        doc_mut[12:] = [10] * (len(doc) - 12)
        _, sig_b = bridge.transform_document(m, doc_mut)
        for name in sig_a:
            self.assertTrue(np.array_equal(sig_a[name][:12], sig_b[name][:12]))

        # Verify entropy-gated factor application: low-entropy confident row is untouched!
        base = np.zeros((4, 8), dtype=np.float32)
        base[0, 2] = 12.0  # very confident (H ~ 0.001)
        base[1] = 0.0      # uniform uncertain (H = log(8) ~ 2.08)
        base[2, 3] = 10.0  # confident (H ~ 0.003)
        base[3] = 0.1      # uniform uncertain
        head = SparseFeatureFactorHead(8, 2)
        head.W[:] = 1.5
        bkts = np.array([0, 1, 0, 1], dtype=np.int64)
        gated = apply_gated_factors(base, [head], [bkts], entropy_threshold=0.5, entropy_scale=1.0, residual_scale=1.0)
        # Confident rows (0, 2) must be bit-identical to base!
        self.assertTrue(np.allclose(gated[0], base[0], atol=1e-7))
        self.assertTrue(np.allclose(gated[2], base[2], atol=1e-7))
        # Uncertain rows (1, 3) get full residual (+1.5)!
        self.assertTrue(np.allclose(gated[1], base[1] + 1.5, atol=1e-6))
        self.assertTrue(np.allclose(gated[3], base[3] + 1.5, atol=1e-6))
        # Default ungated matches base + W
        ungated = apply_gated_factors(base, [head], [bkts])
        self.assertTrue(np.allclose(ungated, base + 1.5, atol=1e-6))
        # tune_entropy_gate returns valid finite dictionary
        tgts = np.array([2, 4, 3, 5], dtype=np.int64)
        tuned = tune_entropy_gate(base, tgts, [head], [bkts])
        self.assertIn("entropy_threshold", tuned)
        self.assertTrue(np.isfinite(tuned["val_nll"]))

    def test_soft_target_distillation_and_rule_internalization(self):
        import copy
        from dataclasses import replace
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer
        from core.arch.semantic_feature_bridge import internalize_verified_rules

        m_cpu = self._build_small_model()
        m_cpu.config = replace(m_cpu.config, weight_decay=0.0, grad_clip=100.0)
        m_gpu = copy.deepcopy(m_cpu)
        rng = np.random.default_rng(77)
        V = m_cpu.vocab_size
        adapt_docs = [rng.integers(1, V, size=18).tolist() for _ in range(4)]
        replay_docs = [rng.integers(1, V, size=16).tolist() for _ in range(2)]
        rule_logits = [rng.normal(0.0, 1.0, (len(d) - 1, V)).astype(np.float32) for d in adapt_docs]

        # Run 1-epoch internalization on CPU
        stat_cpu = internalize_verified_rules(
            m_cpu, adapt_docs, rule_logits,
            replay_docs=replay_docs, adapt_soft_weight=0.7, replay_soft_weight=0.85,
            epochs=1, lr=0.002, docs_per_step=6, max_tokens_per_step=0, use_gpu=False, seed=7,
        )
        self.assertEqual(stat_cpu["n_adapt_docs"], 4)
        self.assertEqual(stat_cpu["n_replay_docs"], 2)
        self.assertEqual(len(stat_cpu["loss_hist"]), 1)
        self.assertTrue(np.isfinite(stat_cpu["loss_hist"][0]))

        # Exact CPU vs GPU parity for internalization (when GPU available)
        if get_memory_tree_gpu_trainer() is not None:
            stat_gpu = internalize_verified_rules(
                m_gpu, adapt_docs, rule_logits,
                replay_docs=replay_docs, adapt_soft_weight=0.7, replay_soft_weight=0.85,
                epochs=1, lr=0.002, docs_per_step=6, max_tokens_per_step=0, use_gpu=True, seed=7,
            )
            self.assertLess(abs(stat_cpu["loss_hist"][0] - stat_gpu["loss_hist"][0]), 1e-4)
            for k in m_cpu.params:
                gd = float(np.max(np.abs(m_cpu._m[k] - m_gpu._m[k]))) * 10.0
                self.assertLess(gd, 1e-4, f"Soft-target GPU grad mismatch on {k}: {gd}")


if __name__ == "__main__":
    unittest.main()
