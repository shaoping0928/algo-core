import unittest

import numpy as np

from core.arch import (
    ContextFeatureConfig,
    ContextFeatureModel,
    ContextFeatureEvidence,
    ContextFeatureLibrary,
    ContextFeatureNode,
    ContextFusionConfig,
    ContextFusionHead,
    ContextFusionModel,
    ContextGateConfig,
    ContextGateHead,
    ContextGateModel,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    ContextVectorConfig,
    ContextVectorizer,
    FeatureComplexity,
    FeatureContentAudit,
    FeatureContentGate,
    FeatureFactorConfig,
    FeatureProfile,
    FeatureSizePenalty,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    SparseFeatureFactorHead,
    StructuralContextModel,
    SuffixContextModel,
    SymbolWorldModel,
    VerifiedLongRangeMemory,
    VerifiedMemoryConfig,
    build_gate_features,
    build_symbol_world,
)


class ContextFeatureTests(unittest.TestCase):
    def test_suffix_and_structural_features(self):
        stream = np.asarray([1, 2, 1, 3], dtype=np.int32)
        config = ContextFeatureConfig(
            orders=(1, 2, 3), structural_weight=0.5,
        )
        suffix = SuffixContextModel(4, config).fit(stream)
        distribution = suffix.distribution(stream, 1)
        self.assertEqual(distribution.shape, (4,))
        self.assertAlmostEqual(float(distribution.sum()), 1.0)
        self.assertGreater(distribution[1], distribution[0])
        # Multiple structural descriptors are deterministically learned.
        vocab = ["<UNK>", "a", "b", "c"]
        structural = StructuralContextModel(vocab, config).fit(stream)
        structural_probs = structural.distribution(stream, 2)
        self.assertEqual(structural_probs.shape, (4,))
        self.assertAlmostEqual(float(structural_probs.sum()), 1.0)
        feature_model = ContextFeatureModel(vocab, config).fit(stream)
        probs = feature_model.probabilities(stream)
        self.assertEqual(probs.shape, (3, 4))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        one = feature_model.distribution(stream, 1)
        np.testing.assert_allclose(probs[1], one, atol=1e-6)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ContextFeatureConfig(orders=())
        with self.assertRaises(ValueError):
            ContextFeatureConfig(orders=(0, 1))
        with self.assertRaises(ValueError):
            ContextFeatureConfig(alpha=0.0)
        with self.assertRaises(ValueError):
            ContextFeatureConfig(structural_weight=1.5)
        with self.assertRaises(ValueError):
            ContextFeatureConfig(run_limit=0)
        config = ContextFeatureConfig(orders=(1,), structural_alpha=2.0)
        model = StructuralContextModel(
            ["<UNK>", "a", "b"], config,
        ).fit([1, 2, 1, 2])
        distribution = model.distribution([1, 2, 1], 2)
        self.assertAlmostEqual(float(distribution.sum()), 1.0)
        with self.assertRaises(ValueError):
            SuffixContextModel(3, config).fit([1, 2]).distribution(
                [1, 2], 5,
            )


class VerifiedMemoryTests(unittest.TestCase):
    def test_retrieval_statistics_and_gating(self):
        hidden = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        targets = np.asarray([1, 2], dtype=np.int64)
        config = VerifiedMemoryConfig(
            k=1, stride=1, similarity_threshold=0.9, weight=0.5,
        )
        memory = VerifiedLongRangeMemory(config).build(
            hidden, targets, vocab_size=4,
        )
        self.assertEqual(memory.size, 2)
        probs, similarity, gap, confidence = memory.retrieve(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
        )
        self.assertEqual(probs.shape, (1, 4))
        self.assertGreaterEqual(float(similarity[0]), 0.99)
        self.assertAlmostEqual(float(probs[0, 1]), 1.0)
        base = np.asarray([[0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
        combined, active = memory.apply(
            base, probs, similarity, confidence,
        )
        self.assertTrue(bool(active[0]))
        self.assertAlmostEqual(float(combined[0, 1]), 0.625)
        low_similarity = np.asarray([0.1], dtype=np.float32)
        combined, active = memory.apply(
            base, probs, low_similarity, confidence,
        )
        self.assertFalse(bool(active[0]))
        np.testing.assert_allclose(combined, base)

        hidden_multi = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
            dtype=np.float32,
        )
        targets_multi = np.asarray([1, 2, 3, 4], dtype=np.int64)
        for config in (
            VerifiedMemoryConfig(center_keys=True),
            VerifiedMemoryConfig(whiten_keys=True),
        ):
            transformed = VerifiedLongRangeMemory(config).build(
                hidden_multi, targets_multi, vocab_size=5,
            )
            if config.whiten_keys:
                self.assertIsNotNone(transformed.mean)
                self.assertEqual(transformed.projection.shape, (2, 2))
            else:
                self.assertIsNotNone(transformed.mean)
                self.assertIsNone(transformed.projection)
            probs_w, similarity, _, confidence_w = transformed.retrieve(
                hidden_multi[:1],
            )
            self.assertEqual(probs_w.shape, (1, 5))
            self.assertTrue(np.isfinite(similarity[0]))
            self.assertTrue(np.isfinite(confidence_w[0]))
        with self.assertRaises(ValueError):
            VerifiedMemoryConfig(center_keys=1)
        with self.assertRaises(ValueError):
            VerifiedMemoryConfig(whiten_keys=1)
        with self.assertRaises(ValueError):
            VerifiedMemoryConfig(whitening_ridge=0.0)

    def test_memory_validation(self):
        with self.assertRaises(ValueError):
            VerifiedMemoryConfig(k=0)
        with self.assertRaises(ValueError):
            VerifiedMemoryConfig(weight=2.0)
        memory = VerifiedLongRangeMemory()
        with self.assertRaises(ValueError):
            memory.retrieve(np.zeros((1, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            VerifiedLongRangeMemory().build(
                np.zeros((3, 2), dtype=np.float32), [1, 2, 3],
                stride=1, vocab_size=2,
            )


class ContextFeatureLibraryTests(unittest.TestCase):
    def test_library_lifecycle_and_validation_evidence(self):
        library = ContextFeatureLibrary(max_nodes=4, promotion_gain=0.01)
        node = library.register(ContextFeatureNode(
            "near_offset", "symbol_offset", {"offset": 2}, level=2,
        ))
        self.assertEqual(node.key, "near_offset@1")
        self.assertEqual(library.active_nodes(), ())
        gain = library.record_validation(
            "near_offset", 3.0, 2.9, 100,
        )
        self.assertAlmostEqual(gain, 0.1)
        self.assertEqual(node.status, "active")
        self.assertEqual(node.evidence.evaluations, 1)
        self.assertAlmostEqual(node.evidence.mean_gain, 0.1)
        rejected = library.register(ContextFeatureNode(
            "bad_offset", "symbol_offset", {"offset": 4},
        ))
        library.record_validation("bad_offset", 3.0, 3.1, 100)
        self.assertEqual(rejected.status, "candidate")
        self.assertEqual(rejected.evidence.rejections, 1)
        with self.assertRaises(ValueError):
            library.register(ContextFeatureNode(
                "near_offset", "symbol_offset", {"offset": 2},
            ))
        with self.assertRaises(ValueError):
            ContextFeatureNode("bad", "symbol_offset", {"offset": -1})
        with self.assertRaises(ValueError):
            ContextFeatureNode("bad_kind", "missing")
        for offset in (3, 4, 5):
            if len(library.nodes()) < library.max_nodes:
                library.register(ContextFeatureNode(
                    f"extra_{offset}", "symbol_offset", {"offset": offset},
                ))
        with self.assertRaises(ValueError):
            library.register(ContextFeatureNode(
                "overflow", "symbol_offset", {"offset": 1},
            ))
        relative_library = ContextFeatureLibrary(
            promotion_gain=0.0, promotion_relative_gain=0.001,
        )
        tiny = relative_library.register(ContextFeatureNode(
            "tiny", "symbol_offset", {"offset": 1},
        ))
        relative_library.record_validation("tiny", 3.0, 2.999, 100)
        self.assertEqual(tiny.status, "candidate")
        self.assertEqual(tiny.evidence.rejections, 1)
        self.assertAlmostEqual(tiny.evidence.mean_relative_gain, 1.0 / 3.0 * 1e-3)
        with self.assertRaises(ValueError):
            ContextFeatureLibrary(promotion_relative_gain=-0.1)
        audit_profiler = FeatureProfiler(
            library, ["<UNK>", "a", "b"],
        )
        audit = audit_profiler.audit([0, 1, 2, 1, 2], node)
        self.assertEqual(audit.samples, 4)
        self.assertGreaterEqual(audit.unique_buckets, 1)
        self.assertGreaterEqual(audit.top_bucket_share, 1.0 / 4)
        self.assertGreaterEqual(audit.normalized_entropy, 0.0)
        before_rejections = rejected.evidence.rejections
        library.record_rejection("bad_offset", "role_proxy")
        self.assertEqual(
            rejected.evidence.rejections, before_rejections + 1,
        )
        self.assertIn("role_proxy", rejected.metadata["rejection_reasons"])

        staged_library = ContextFeatureLibrary(min_validations=2)
        staged = staged_library.register(ContextFeatureNode(
            "staged", "symbol_offset", {"offset": 1},
        ))
        staged_library.record_validation("staged", 3.0, 2.9, 100)
        self.assertEqual(staged.status, "candidate")
        staged_library.record_validation("staged", 3.0, 2.8, 100)
        self.assertEqual(staged.status, "active")
        rejected = staged_library.register(ContextFeatureNode(
            "staged_rejected", "symbol_offset", {"offset": 2},
        ))
        staged_library.record_validation("staged_rejected", 3.0, 3.1, 100)
        staged_library.record_validation("staged_rejected", 3.0, 2.8, 100)
        self.assertEqual(rejected.status, "candidate")
        self.assertEqual(rejected.evidence.rejections, 1)

    def test_feature_content_gate_rejects_role_and_collapsed_buckets(self):
        gate = FeatureContentGate(
            max_role_mi=0.25, min_normalized_entropy=0.25,
            max_top_bucket_share=0.8,
        )
        collapsed = FeatureContentAudit(
            samples=100, unique_buckets=100, top_bucket=1,
            top_bucket_share=0.736, entropy=0.5,
            normalized_entropy=0.212,
        )
        self.assertEqual(
            gate.check(collapsed, role_mi=0.1), "low_bucket_entropy",
        )
        self.assertEqual(
            gate.check(collapsed, role_mi=0.6), "low_bucket_entropy",
        )
        flat = FeatureContentAudit(
            samples=100, unique_buckets=10, top_bucket=1,
            top_bucket_share=0.85, entropy=1.0,
            normalized_entropy=0.9,
        )
        self.assertEqual(
            gate.check(flat, role_mi=0.1), "top_bucket_collapse",
        )
        healthy = FeatureContentAudit(
            samples=100, unique_buckets=10, top_bucket=1,
            top_bucket_share=0.3, entropy=1.0,
            normalized_entropy=0.9,
        )
        self.assertIsNone(gate.check(healthy, role_mi=0.1))
        with self.assertRaises(ValueError):
            FeatureContentGate(min_normalized_entropy=-0.1)

    def test_size_penalty_adjusts_validation_and_complexity(self):
        penalty = FeatureSizePenalty(per_node=0.01, per_bucket_bit=0.001)
        self.assertAlmostEqual(
            penalty.penalty(FeatureComplexity(1, 0, 0, 1, 4, 2.0)),
            0.012,
        )
        with self.assertRaises(ValueError):
            FeatureSizePenalty(per_node=-0.1)
        with self.assertRaises(ValueError):
            FeatureSizePenalty(per_bucket_bit=float("nan"))
        library = ContextFeatureLibrary(
            vocab_size=4, size_penalty=penalty, promotion_gain=0.0,
        )
        node = library.register(ContextFeatureNode(
            "off", "symbol_offset", {"offset": 1}, level=2,
        ))
        raw_gain = library.record_validation(
            "off", 1.0, 0.985, 100,
        )
        expected_penalty = 0.01 + 0.001 * float(np.log2(5))
        self.assertAlmostEqual(raw_gain, 0.015)
        self.assertEqual(node.status, "active")
        self.assertAlmostEqual(
            node.evidence.size_penalty_last, expected_penalty,
        )
        self.assertAlmostEqual(
            node.evidence.adjusted_gain_last,
            0.015 - expected_penalty,
        )
        self.assertEqual(
            node.metadata["complexity"]["bucket_count"], 5,
        )
        self.assertAlmostEqual(
            node.metadata["size_penalty"], expected_penalty,
        )
        weak = library.register(ContextFeatureNode(
            "weak", "symbol_offset", {"offset": 2}, level=2,
        ))
        library.record_validation("weak", 1.0, 0.995, 100)
        self.assertEqual(weak.status, "candidate")
        self.assertEqual(weak.evidence.rejections, 1)
        with self.assertRaises(TypeError):
            ContextFeatureLibrary(size_penalty=object())
        with self.assertRaises(ValueError):
            ContextFeatureLibrary(vocab_size=0)
        no_vocab = ContextFeatureLibrary()
        segment = no_vocab.register(ContextFeatureNode(
            "seg", "segment_length", {"buckets": (2, 4)}, level=2,
        ))
        self.assertEqual(no_vocab.complexity(segment).bucket_count, 3)
        self.assertAlmostEqual(
            no_vocab.complexity(segment).bucket_bits,
            float(np.log2(3)),
        )
        left = library.register(ContextFeatureNode(
            "left_len", "segment_length", {"buckets": (2,)}, level=2,
        ))
        right = library.register(ContextFeatureNode(
            "right_len", "segment_length", {"buckets": (2, 4)}, level=2,
        ))
        pair = library.register(ContextFeatureNode(
            "pair_len", "pair_compose",
            {
                "left": {"feature_id": left.feature_id, "version": 1},
                "right": {"feature_id": right.feature_id, "version": 1},
                "max_buckets": 20,
            },
            level=3,
        ))
        pair_complexity = library.complexity(pair)
        self.assertEqual(pair_complexity.leaves, 2)
        self.assertEqual(pair_complexity.compositions, 1)
        self.assertEqual(pair_complexity.depth, 1)
        self.assertEqual(pair_complexity.nodes, 3)
        self.assertEqual(pair_complexity.bucket_count, 6)
        with self.assertRaises(ValueError):
            FeatureProfiler(
                ContextFeatureLibrary(vocab_size=3),
                ["<UNK>", "a", "b", "c"],
            )

    def test_profiler_buckets_for_all_kinds(self):
        library = ContextFeatureLibrary(max_nodes=8)
        offset = library.register(ContextFeatureNode(
            "off", "symbol_offset", {"offset": 2},
        ))
        start = library.register(ContextFeatureNode(
            "start", "segment_start",
        ))
        length = library.register(ContextFeatureNode(
            "len", "segment_length", {"buckets": (2, 4)},
        ))
        recency = library.register(ContextFeatureNode(
            "rec", "symbol_recency",
            {"max_distance": 8, "buckets": (1, 2, 4)},
        ))
        profiler = FeatureProfiler(
            library, ["<UNK>", "a", "b", "\n", "c"], boundary_ids=(3,),
        )
        stream = [1, 2, 3, 4, 1, 2, 4, 1]
        np.testing.assert_array_equal(
            profiler.buckets(stream, offset), [0, 0, 2, 3, 4, 5, 2],
        )
        np.testing.assert_array_equal(
            profiler.buckets(stream, start), [2, 2, 0, 5, 5, 5, 5],
        )
        np.testing.assert_array_equal(
            profiler.buckets(stream, length), [0, 0, 0, 0, 0, 1, 1],
        )
        rec = profiler.buckets(stream, recency)
        self.assertEqual(len(rec), 7)
        self.assertTrue(np.all((rec >= 0) & (rec < 4)))
        profiles = profiler.profiles(stream, [offset, start])
        self.assertEqual(set(profiles), {"off@1", "start@1"})
        profile = profiler.profile_at(stream, 2, [offset, start])
        self.assertIsInstance(profile, FeatureProfile)
        self.assertEqual(profile.get("off"), 2)
        self.assertEqual(profile.get("start"), 0)
        self.assertIsNone(profile.get("missing"))
        with self.assertRaises(ValueError):
            profiler.profile_at(stream, 99, [offset])
        diversity = library.register(ContextFeatureNode(
            "diversity", "window_diversity",
            {"window": 3, "buckets": (1, 2, 3)},
        ))
        dominant = library.register(ContextFeatureNode(
            "dominant", "segment_dominant",
        ))
        suffix_recency = library.register(ContextFeatureNode(
            "suffix_rec", "suffix_recency",
            {"order": 2, "max_distance": 8, "buckets": (1, 2, 4)},
        ))
        composed = library.register(ContextFeatureNode(
            "composed", "pair_compose",
            {
                "left": {"feature_id": "len", "version": 1},
                "right": {"feature_id": "rec", "version": 1},
            },
            level=3,
        ))
        div = profiler.buckets(stream, diversity)
        self.assertEqual(div.shape, (7,))
        self.assertTrue(np.all((div >= 0) & (div < 3)))
        dom = profiler.buckets(stream, dominant)
        self.assertTrue(np.all((dom >= 0) & (dom < 6)))
        sr = profiler.buckets(stream, suffix_recency)
        self.assertEqual(sr.shape, (7,))
        left_buckets = profiler.buckets(stream, length)
        right_buckets = profiler.buckets(stream, recency)
        right_count = profiler.bucket_count(recency)
        np.testing.assert_array_equal(
            profiler.buckets(stream, composed),
            left_buckets * right_count + right_buckets,
        )
        self.assertEqual(
            profiler.bucket_count(composed),
            profiler.bucket_count(length) * right_count,
        )
        with self.assertRaises(ValueError):
            library.register(ContextFeatureNode(
                "bad_compose", "pair_compose",
                {
                    "left": {"feature_id": "len", "version": 1},
                    "right": {"feature_id": "rec", "version": 1},
                },
                level=2,
            ))


class FeatureFactorHeadTests(unittest.TestCase):
    def test_sparse_factor_training_and_application(self):
        rng = np.random.default_rng(0)
        base_logits = rng.normal(size=(64, 5)).astype(np.float32)
        buckets = rng.integers(0, 7, size=64)
        targets = rng.integers(1, 5, size=64)
        config = FeatureFactorConfig(
            lr=0.05, epochs=5, batch_size=16, seed=0,
        )
        head = SparseFeatureFactorHead(5, 7, config)
        np.testing.assert_allclose(
            head.apply_logits(base_logits, buckets), base_logits,
        )
        head.fit(base_logits, buckets, targets)
        self.assertTrue(np.isfinite(head.last_loss))
        self.assertGreater(float(np.abs(head.W).sum()), 0.0)
        residual = head.residual(buckets)
        self.assertEqual(residual.shape, (64, 5))
        residual_target = np.zeros_like(base_logits)
        head.add_to_residual(residual_target, buckets, scale=0.5)
        np.testing.assert_allclose(residual_target, 0.5 * residual)
        with self.assertRaises(ValueError):
            head.apply_logits(base_logits, buckets + 100)
        with self.assertRaises(ValueError):
            head.fit(base_logits, buckets[:5], targets)
        with self.assertRaises(ValueError):
            FeatureFactorConfig(lr=0.0)


class FeatureProposalEngineTests(unittest.TestCase):
    def test_engine_proposes_ranks_and_composes_features(self):
        vocab = ["<UNK>", "a", "b", "c", "d", "e"]
        library = ContextFeatureLibrary(max_nodes=16)
        profiler = FeatureProfiler(library, vocab)
        engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=4, max_primitive_proposals=3,
                windows=(2, 4), max_compositions=1,
            ),
        )
        train = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4]
        val = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        proposals = engine.propose_primitives(train, val)
        self.assertGreater(len(proposals), 3)
        ranks = [item.discovery_rank for item in proposals]
        self.assertEqual(ranks, list(range(1, len(proposals) + 1)))
        scores = [item.discovery_score for item in proposals]
        self.assertEqual(scores, sorted(scores, reverse=True))
        selected = [item for item in proposals if item.selected]
        self.assertEqual(len(selected), 3)
        for item in selected:
            registered = library.get(
                item.feature_id, item.node.version,
            )
            self.assertEqual(registered.status, "candidate")
            self.assertEqual(
                registered.metadata["proposed_by"], item.operator,
            )
            self.assertEqual(registered.metadata["trigger"], "context_scan")
            self.assertIn("discovery_score", registered.metadata)
            summary = item.summary()
            self.assertEqual(summary["feature_key"], registered.key)
            self.assertEqual(summary["level"], registered.level)
            self.assertEqual(summary["version"], registered.version)
            self.assertEqual(summary["bucket_count"], profiler.bucket_count(registered))
            self.assertEqual(
                summary["registered_metadata"], registered.metadata,
            )
            self.assertAlmostEqual(
                summary["discovery_score"],
                summary["raw_discovery_score"] - summary["size_penalty"],
            )
            self.assertIsNotNone(summary["complexity"])
            self.assertIn("size_penalty", registered.metadata)
        for item in proposals:
            if item.selected:
                continue
            self.assertEqual(item.status, "not_selected")
            self.assertEqual(item.rejection_reason, "selection_budget")
            self.assertEqual(item.summary()["status"], "not_selected")
        active = [item.node for item in selected]
        for node in active:
            library.promote(node.feature_id, node.version)
        composed = engine.propose_compositions(active, train, val)
        self.assertGreaterEqual(len(composed), 1)
        chosen = [item for item in composed if item.selected]
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0].kind, "pair_compose")
        self.assertEqual(chosen[0].operator, "pair_compose")
        self.assertEqual(chosen[0].trigger, "active_composition")
        self.assertEqual(len(chosen[0].parents), 2)
        self.assertEqual(
            chosen[0].node.level,
            max(parent.level for parent in active) + 1,
        )
        self.assertEqual(
            chosen[0].summary()["parents"],
            [list(parent) for parent in chosen[0].parents],
        )
        with self.assertRaises(ValueError):
            FeatureProposalConfig(max_offset=0)
        with self.assertRaises(TypeError):
            FeatureProposalEngine(library, object())
        with self.assertRaises(ValueError):
            FeatureProposalEngine(library, profiler, vocab_size=99)

    def test_include_zero_offset_is_opt_in(self):
        vocab = ["<UNK>", "a", "b", "c"]
        library = ContextFeatureLibrary(max_nodes=16)
        profiler = FeatureProfiler(library, vocab)
        train = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        val = [1, 2, 3, 1, 2, 3]
        default_engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=2, max_primitive_proposals=1, windows=(2,),
            ),
        )
        default_ids = [
            item.feature_id
            for item in default_engine.propose_primitives(train, val)
        ]
        self.assertNotIn("offset_scan_0", default_ids)
        offset_library = ContextFeatureLibrary(max_nodes=16)
        offset_profiler = FeatureProfiler(offset_library, vocab)
        offset_engine = FeatureProposalEngine(
            offset_library, offset_profiler,
            config=FeatureProposalConfig(
                max_offset=2, max_primitive_proposals=1, windows=(2,),
                include_zero_offset=True,
            ),
        )
        proposals = offset_engine.propose_primitives(train, val)
        ids = [item.feature_id for item in proposals]
        self.assertIn("offset_scan_0", ids)
        zero = next(item for item in proposals if item.feature_id == "offset_scan_0")
        self.assertEqual(zero.node.params["offset"], 0)
        buckets = offset_profiler.buckets(train, zero.node)
        np.testing.assert_array_equal(buckets, np.asarray(train[:-1]) + 1)
        with self.assertRaises(ValueError):
            FeatureProposalConfig(include_zero_offset="yes")

    def test_composition_records_bucket_budget_skips(self):
        vocab = ["<UNK>", "a", "b", "c"]
        library = ContextFeatureLibrary(max_nodes=8)
        profiler = FeatureProfiler(library, vocab)
        first = library.register(ContextFeatureNode(
            "dominant", "segment_dominant", {}, level=2,
        ))
        library.promote("dominant")
        second = library.register(ContextFeatureNode(
            "offset", "symbol_offset", {"offset": 1}, level=2,
        ))
        library.promote("offset")
        engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=1, max_primitive_proposals=1,
                windows=(2,), max_compositions=1, max_bucket_count=10,
                composition_mode="product",
            ),
        )
        train = [1, 2, 3, 4] * 5
        val = [1, 2, 3, 4] * 4
        composed = engine.propose_compositions(
            [first, second], train, val,
        )
        self.assertEqual(len(composed), 1)
        skipped = composed[0]
        self.assertEqual(skipped.status, "skipped")
        self.assertFalse(skipped.selected)
        self.assertEqual(skipped.bucket_count, 25)
        self.assertIn("bucket_budget_exceeded", skipped.rejection_reason)
        summary = skipped.summary()
        self.assertEqual(summary["feature_key"], "compose_dominant_offset@1")
        self.assertEqual(summary["bucket_count"], 25)
        self.assertEqual(summary["params"]["max_buckets"], 10)
        self.assertEqual(summary["registered_metadata"], None)
        with self.assertRaises(ValueError):
            FeatureProposalConfig(composition_mode="unknown")
        FeatureProposalConfig(adaptive_smoothing=False)
        with self.assertRaises(ValueError):
            FeatureProposalConfig(adaptive_smoothing="yes")
        with self.assertRaises(ValueError):
            FeatureProposalConfig(reserve_exact_composition=1)

    def test_exact_composition_is_reserved_under_budget(self):
        vocab = ["<UNK>", "a", "b", "c"]
        library = ContextFeatureLibrary(max_nodes=16)
        profiler = FeatureProfiler(library, vocab)
        dominant = library.register(ContextFeatureNode(
            "dominant", "segment_dominant", {}, level=2,
        ))
        length = library.register(ContextFeatureNode(
            "length", "segment_length", {"buckets": (2,)}, level=2,
        ))
        diversity = library.register(ContextFeatureNode(
            "diversity", "window_diversity",
            {"window": 2, "buckets": (1, 2, 3)}, level=2,
        ))
        for node in (dominant, length, diversity):
            library.promote(node.feature_id)
        engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=1, max_primitive_proposals=1,
                windows=(2,), max_compositions=1, max_bucket_count=6,
                composition_mode="folded", reserve_exact_composition=True,
            ),
        )
        train = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
        val = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
        composed = engine.propose_compositions(
            [dominant, length, diversity], train, val,
        )
        selected = [item for item in composed if item.selected]
        self.assertEqual(len(selected), 1)
        chosen = selected[0]
        self.assertLessEqual(chosen.bucket_count, 6)
        self.assertEqual(
            chosen.node.metadata["selection_policy"], "reserve_exact",
        )
        self.assertEqual(
            chosen.node.metadata["raw_bucket_count"], chosen.bucket_count,
        )
        decisions = engine.composition_decisions
        self.assertTrue(any(
            decision.get("rejection_reason") == "selection_budget"
            for decision in decisions
        ))

    def test_folded_composition_reuses_and_recomposes_active_features(self):
        vocab = ["<UNK>", "a", "b", "c", "d"]
        library = ContextFeatureLibrary(max_nodes=16)
        profiler = FeatureProfiler(library, vocab)
        dominant = library.register(ContextFeatureNode(
            "dominant", "segment_dominant", {}, level=2,
        ))
        offset = library.register(ContextFeatureNode(
            "offset", "symbol_offset", {"offset": 1}, level=2,
        ))
        length = library.register(ContextFeatureNode(
            "length", "segment_length", {"buckets": (2, 4)}, level=2,
        ))
        for node in (dominant, offset, length):
            library.promote(node.feature_id)
        engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=1, max_primitive_proposals=1,
                windows=(2,), max_compositions=1, max_bucket_count=10,
                composition_mode="folded", max_composition_rounds=2,
            ),
        )
        train = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
        val = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
        validated = []

        def validate(proposal, round_index):
            validated.append((round_index, proposal.feature_id))
            library.promote(proposal.node.feature_id, proposal.node.version)
            return {"promoted": True}

        rounds = engine.run_composition_rounds(
            train, val, validate, max_rounds=2,
        )
        self.assertEqual(len(rounds), 2)
        first, second = rounds
        self.assertTrue(first["promoted"])
        self.assertIsNone(first["stopped_reason"])
        self.assertEqual(
            second["stopped_reason"], "max_rounds_reached",
        )
        self.assertTrue(set(first["promoted"]).issubset(
            set(second["active_before"]),
        ))
        first_proposal = first["proposal_summaries"][0]
        self.assertEqual(first_proposal["params"]["mode"], "folded")
        self.assertEqual(first_proposal["bucket_count"], 10)
        self.assertGreater(
            first_proposal["registered_metadata"]["raw_bucket_count"], 10,
        )
        self.assertIn(
            "pair_folded(", first_proposal["expression"],
        )
        self.assertEqual(
            first_proposal["registered_metadata"]["composition_round"], 1,
        )
        first_node = library.get(
            first_proposal["feature_id"],
            first_proposal["version"],
        )
        self.assertEqual(first_node.metadata["composition_depth"], 1)
        second_proposals = second["proposal_summaries"]
        self.assertTrue(second_proposals)
        composed_second = [
            proposal for proposal in second_proposals
            if proposal["kind"] == "pair_compose"
        ]
        self.assertTrue(composed_second)
        second_proposal = composed_second[0]
        self.assertEqual(
            second_proposal["registered_metadata"]["composition_round"], 2,
        )
        self.assertEqual(
            second_proposal["registered_metadata"]["composition_depth"], 2,
        )
        self.assertIn(
            first_node.key,
            second_proposal["registered_metadata"]["ancestor_keys"],
        )
        self.assertTrue(
            any(
                decision["rejection_reason"] == "already_attempted"
                for decision in second["decisions"]
            )
        )
        self.assertEqual(len(validated), 2)
        reused = [
            node for node in library.nodes()
            if node.metadata.get("reuse_count", 0) > 0
        ]
        self.assertTrue(reused)
        self.assertTrue(
            np.all(profiler.buckets(train, first_node) < 10)
        )


class ContextVectorTests(unittest.TestCase):
    def test_context_vectorizer_is_deterministic_and_normalized(self):
        vocab = ["<UNK>", "a", "b", "c", "\n"]
        config = ContextVectorConfig(dim=16, window=3, orders=(2, 3))
        first = ContextVectorizer(vocab, config).encode([1, 2, 3, 1, 2])
        second = ContextVectorizer(vocab, config).encode([1, 2, 3, 1, 2])
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, (4, 16))
        norms = np.linalg.norm(first, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)
        vector = ContextVectorizer(vocab, config).encode_position(
            [1, 2, 3, 1, 2], 3,
        )
        np.testing.assert_allclose(vector, first[3])
        with self.assertRaises(ValueError):
            ContextVectorConfig(dim=0)
        with self.assertRaises(ValueError):
            ContextVectorConfig(orders=())
        with self.assertRaises(ValueError):
            ContextVectorizer(vocab, config).encode_position([], 0)
        with self.assertRaises(ValueError):
            ContextVectorizer(vocab, config).encode_position([1, 2], -1)


class ContextFusionTests(unittest.TestCase):
    def test_fusion_head_trains_residual_logits(self):
        rng = np.random.default_rng(0)
        base_logits = rng.normal(size=(64, 5)).astype(np.float32)
        vectors = rng.normal(size=(64, 8)).astype(np.float32)
        targets = rng.integers(1, 5, size=64)
        config = ContextFusionConfig(
            vector=ContextVectorConfig(dim=8),
            lr=0.05, epochs=5, batch_size=16, seed=0,
        )
        head = ContextFusionHead(5, 8, config)
        before = head.apply_logits(base_logits, vectors)
        np.testing.assert_allclose(before, base_logits)
        head.fit(base_logits, vectors, targets)
        self.assertTrue(np.isfinite(head.last_loss))
        self.assertGreater(float(np.abs(head.W).sum()), 0.0)
        probs = head.predict_probs(base_logits, vectors)
        self.assertEqual(probs.shape, (64, 5))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        with self.assertRaises(ValueError):
            ContextFusionHead(5, 8, config).fit(
                base_logits, vectors[:10], targets,
            )
        with self.assertRaises(ValueError):
            ContextFusionConfig(lr=0.0)

    def test_context_fusion_model_predict_and_generate(self):
        vocab = ["<UNK>", "a", "b", "c", "d"]
        model = build_symbol_world(
            vocab, hidden_dim=16, batch_size=8, seed=0,
            propagation="conditional",
        )
        wrapper = ContextualSymbolModel(
            model,
            ContextualSymbolConfig(
                ContextFeatureConfig(orders=(1, 2)),
                VerifiedMemoryConfig(k=2, stride=1, weight=0.2),
                context_weight=0.3,
            ),
        )
        fusion = ContextFusionModel(
            wrapper,
            ContextFusionConfig(
                vector=ContextVectorConfig(dim=16, window=3, orders=(2,)),
                lr=0.02, epochs=2, batch_size=8, seed=0,
            ),
        )
        tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 1, 2]
        fusion.fit_stream(
            tokens, epochs=1, stream_chunks=2, window_steps=8,
        )
        probs = fusion.predict_stream(tokens)
        self.assertEqual(probs.shape, (14, 5))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        plain = fusion.predict_stream(
            tokens, use_fusion=False, use_memory=False,
        )
        self.assertEqual(plain.shape, probs.shape)
        metrics = fusion.evaluate_stream(tokens)
        self.assertEqual(metrics["tokens"], 14)
        self.assertTrue(np.isfinite(metrics["nll"]))
        generated = fusion.generate(
            [1, 2, 3], length=5, temperature=0.8, top_k=3,
            seed=3, use_fusion=True, use_memory=True,
        )
        self.assertEqual(len(generated), 5)
        self.assertTrue(all(0 < token < 5 for token in generated))
        with self.assertRaises(TypeError):
            ContextFusionModel(object())


class ContextGateTests(unittest.TestCase):
    def test_gate_features_blend_and_fit(self):
        base = np.asarray([
            [0.7, 0.2, 0.1], [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7], [0.3, 0.3, 0.4],
        ], dtype=np.float32)
        context = np.asarray([
            [0.2, 0.7, 0.1], [0.6, 0.2, 0.2],
            [0.2, 0.1, 0.7], [0.4, 0.4, 0.2],
        ], dtype=np.float32)
        vectors = np.ones((4, 4), dtype=np.float32)
        features = build_gate_features(base, context, vectors)
        self.assertEqual(features.shape, (4, 11))
        config = ContextGateConfig(
            vector=ContextVectorConfig(dim=4),
            lr=0.05, epochs=5, batch_size=2, seed=0,
        )
        head = ContextGateHead(11, config)
        targets = np.asarray([1, 0, 2, 1])
        true_base = base[np.arange(4), targets]
        true_context = context[np.arange(4), targets]
        head.fit(features, true_base, true_context, targets)
        self.assertTrue(np.isfinite(head.last_loss))
        blended, gates = head.blend(base, context, features)
        self.assertEqual(blended.shape, base.shape)
        np.testing.assert_allclose(blended.sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all((gates > 0.0) & (gates < 1.0)))
        with self.assertRaises(ValueError):
            build_gate_features(base, context[:2], vectors)
        with self.assertRaises(ValueError):
            ContextGateConfig(initial_weight=1.0)

    def test_context_gate_model_predict_and_generate(self):
        vocab = ["<UNK>", "a", "b", "c", "d"]
        model = build_symbol_world(
            vocab, hidden_dim=16, batch_size=8, seed=0,
            propagation="conditional",
        )
        wrapper = ContextualSymbolModel(
            model,
            ContextualSymbolConfig(
                ContextFeatureConfig(orders=(1, 2)),
                VerifiedMemoryConfig(k=2, stride=1, weight=0.2),
                context_weight=0.3,
            ),
        )
        gated = ContextGateModel(
            wrapper,
            ContextGateConfig(
                vector=ContextVectorConfig(dim=16, window=3, orders=(2,)),
                lr=0.02, epochs=2, batch_size=8, seed=0,
            ),
        )
        tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 1, 2]
        with self.assertRaises(ValueError):
            gated.fit_stream(
                tokens, epochs=1, stream_chunks=2, window_steps=8,
            )
        gated.fit_stream(
            tokens, epochs=1, stream_chunks=2, window_steps=8,
            gate_tokens=tokens[1:] + tokens[:1],
        )
        probs = gated.predict_stream(tokens)
        self.assertEqual(probs.shape, (14, 5))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        plain = gated.predict_stream(
            tokens, use_gate=False, use_memory=False,
        )
        self.assertEqual(plain.shape, probs.shape)
        result = gated.evaluate_stream(tokens)
        self.assertEqual(result["tokens"], 14)
        self.assertTrue(np.isfinite(result["nll"]))
        generated = gated.generate(
            [1, 2, 3], length=5, temperature=0.8, top_k=3,
            seed=3, use_gate=True, use_memory=True,
        )
        self.assertEqual(len(generated), 5)
        self.assertTrue(all(0 < token < 5 for token in generated))
        with self.assertRaises(TypeError):
            ContextGateModel(object())


class ContextualSymbolTests(unittest.TestCase):
    @staticmethod
    def _system():
        vocab = ["<UNK>", "a", "b", "c", "d"]
        model = build_symbol_world(
            vocab, hidden_dim=16, batch_size=8, seed=0,
            propagation="conditional",
        )
        config = ContextualSymbolConfig(
            ContextFeatureConfig(orders=(1, 2), structural_weight=0.5),
            VerifiedMemoryConfig(
                k=2, stride=1, similarity_threshold=0.0,
                confidence_threshold=0.0, weight=0.2,
            ),
            context_weight=0.3,
        )
        wrapper = ContextualSymbolModel(model, config)
        tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 1, 2]
        wrapper.fit_stream(
            tokens, epochs=1, stream_chunks=2, window_steps=8,
        )
        return wrapper, model, tokens

    def test_fit_predict_and_evaluate(self):
        wrapper, model, tokens = self._system()
        self.assertGreater(wrapper.memory.size, 0)
        base = wrapper.baseline_probabilities(tokens)
        self.assertEqual(base.shape, (len(tokens) - 1, len(wrapper.vocab)))
        plain = wrapper.predict_stream(
            tokens, use_context=False, use_memory=False,
        )
        np.testing.assert_allclose(base, plain, atol=1e-6)
        combined = wrapper.predict_stream(tokens)
        np.testing.assert_allclose(combined.sum(axis=1), 1.0, atol=1e-4)
        normalized = model.encoder.normalize_ids(tokens)
        np.testing.assert_allclose(
            wrapper.predict_stream(tokens),
            wrapper.predict_stream(normalized),
            atol=1e-6,
        )
        metrics = wrapper.evaluate_stream(tokens)
        self.assertEqual(metrics["tokens"], len(tokens) - 1)
        self.assertTrue(np.isfinite(metrics["nll"]))
        self.assertGreaterEqual(metrics["top1"], 0.0)
        self.assertLessEqual(metrics["top1"], 1.0)

    def test_generation_modes(self):
        wrapper, model, tokens = self._system()
        prompt = [1, 2, 3]
        for use_context, use_memory in (
            (False, False), (True, False), (False, True), (True, True),
        ):
            generated = wrapper.generate(
                prompt, length=6, temperature=0.8, top_k=3,
                seed=4, use_context=use_context, use_memory=use_memory,
            )
            self.assertEqual(len(generated), 6)
            self.assertTrue(all(isinstance(token, int) for token in generated))
            self.assertTrue(all(0 < token < len(wrapper.vocab) for token in generated))
        with self.assertRaises(ValueError):
            ContextualSymbolConfig(context_weight=1.5)
        with self.assertRaises(TypeError):
            ContextualSymbolModel(object())
        new_config = ContextualSymbolConfig(
            ContextFeatureConfig(orders=(1, 2)),
            VerifiedMemoryConfig(k=2, stride=1, weight=0.0),
            context_weight=0.0,
        )
        wrapper.reconfigure(new_config)
        self.assertEqual(wrapper.memory.config.weight, 0.0)
        self.assertEqual(
            wrapper.context_features.suffix.config, new_config.context,
        )
        with self.assertRaises(TypeError):
            wrapper.reconfigure(object())


if __name__ == "__main__":
    unittest.main()
