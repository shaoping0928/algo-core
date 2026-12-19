"""Tests for unsupervised symbol classes, anchor primitives, conditional scoring, and joint refit."""
from __future__ import annotations

import unittest
import numpy as np

from core.arch import (
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureFactorConfig,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    SparseFeatureFactorHead,
    discover_anchor_tokens,
    discover_symbol_classes,
    joint_fit_factors,
)
from probes.sentence_curriculum_probe import build_tiers, run_tier


class TestStructuredTextDiscovery(unittest.TestCase):
    def test_discover_symbol_classes_groups_distributional_equivalents_only(self) -> None:
        # Construct anonymous token stream: A B C D . with
        # A in {1,2,3}, B in {4,5}, C in {6,7,8}, D = 9 (delimiter).
        # Token 10 appears in BOTH A and C positions -> ambiguous, must NOT merge!
        rng = np.random.default_rng(123)
        seq = []
        for _ in range(400):
            a = int(rng.choice([1, 2, 3, 10]))
            b = int(rng.choice([4, 5]))
            c = int(rng.choice([6, 7, 8, 10]))
            seq.extend([a, b, c, 9])
        stream = np.asarray(seq, dtype=np.int64)
        cmap, num_classes = discover_symbol_classes(stream, vocab_size=11, min_similarity=0.82)
        self.assertEqual(cmap[0], 0)
        self.assertEqual(cmap[1], cmap[2])
        self.assertEqual(cmap[2], cmap[3])
        self.assertEqual(cmap[4], cmap[5])
        self.assertEqual(cmap[6], cmap[7])
        self.assertEqual(cmap[7], cmap[8])
        # Distinct structural groups must stay separate, and ambiguous token 10 must stay separate.
        self.assertEqual(len({cmap[1], cmap[4], cmap[6], cmap[9], cmap[10]}), 5)
        self.assertEqual(num_classes, 6)

    def test_discover_anchor_tokens_finds_delimiters_without_hardcoding(self) -> None:
        rng = np.random.default_rng(7)
        seq = []
        # Token 7 is the structural boundary; fillers come from 1..6.
        for _ in range(300):
            length = int(rng.choice([3, 4]))
            seq.extend(rng.integers(1, 7, size=length).tolist())
            seq.append(7)
        stream = np.asarray(seq, dtype=np.int64)
        anchors = discover_anchor_tokens(stream, vocab_size=8, max_anchors=2)
        self.assertIn(7, anchors)
        self.assertEqual(anchors[0], 7)

    def test_anchor_slot_is_strictly_causal_and_variable_length_invariant(self) -> None:
        # Two variable-length sentences delimited by anchor=9:
        # [9, 1, 2, 3, 9, 1, 4, 5, 6, 9, 2, 7]
        # At index 4 (stream[4]=9, predicting index 5 which is '1'):
        #   occurrence=1, slot_offset=+1 -> target_idx=5 > position=4 -> MUST return 0 (causal!).
        #   occurrence=2, slot_offset=+1 -> anchor at idx 0 -> target_idx=1 <= 4 -> returns 1+1=2!
        # At index 9 (stream[9]=9, predicting index 10):
        #   occurrence=2, slot_offset=+1 -> anchor at idx 4 -> target_idx=5 <= 9 -> returns 1+1=2!
        stream = np.asarray([9, 1, 2, 3, 9, 1, 4, 5, 6, 9, 2, 7], dtype=np.int64)
        lib = ContextFeatureLibrary(vocab_size=10)
        profiler = FeatureProfiler(lib, [str(i) for i in range(10)])

        n_occ1_p1 = ContextFeatureNode("a_o1_p1", "anchor_slot", {"anchor": 9, "occurrence": 1, "slot_offset": 1})
        b1 = profiler.buckets(stream, n_occ1_p1)
        # At positions 0, 4, 9 (on the anchor itself), slot +1 is in the future -> must be 0!
        self.assertEqual(int(b1[0]), 0)
        self.assertEqual(int(b1[4]), 0)
        self.assertEqual(int(b1[9]), 0)
        # At position 1 (after anchor 0, stream[1]=1 is in the past), returns 1+1=2!
        self.assertEqual(int(b1[1]), 2)

        n_occ2_p1 = ContextFeatureNode("a_o2_p1", "anchor_slot", {"anchor": 9, "occurrence": 2, "slot_offset": 1})
        b2 = profiler.buckets(stream, n_occ2_p1)
        # At BOTH pos 4 (after 3-filler sentence) AND pos 9 (after 4-filler sentence),
        # occurrence=2 slot +1 recovers the exact first symbol of the previous sentence!
        self.assertEqual(int(b2[4]), 2)
        self.assertEqual(int(b2[9]), 2)

        n_dist = ContextFeatureNode("a_dist", "anchor_distance", {"anchor": 9, "max_distance": 6})
        bd = profiler.buckets(stream, n_dist)
        self.assertEqual(bd[:6].tolist(), [0, 1, 2, 3, 0, 1])

    def test_conditional_residual_score_suppresses_redundant_echoes(self) -> None:
        # Periodic stream [1, 2, 3, 4] repeated: offset_0 and offset_4 are identical!
        stream = np.asarray([1, 2, 3, 4] * 120, dtype=np.int64)
        lib = ContextFeatureLibrary(vocab_size=5)
        profiler = FeatureProfiler(lib, [str(i) for i in range(5)])
        engine = FeatureProposalEngine(lib, profiler, config=FeatureProposalConfig(include_zero_offset=True))
        n0 = ContextFeatureNode("o0", "symbol_offset", {"offset": 0})
        n4 = ContextFeatureNode("o4", "symbol_offset", {"offset": 4})
        # Unconditional: both score identically high.
        s0 = engine._score(n0, stream, stream)
        s4 = engine._score(n4, stream, stream)
        self.assertGreater(s0, 1.0)
        self.assertGreater(s4, 1.0)
        self.assertAlmostEqual(s0, s4, delta=0.05)
        # After fitting o0 into base logits, conditional score of redundant o4 drops near 0!
        base = np.zeros((len(stream) - 1, 5), dtype=np.float32)
        head = SparseFeatureFactorHead(5, profiler.bucket_count(n0), FeatureFactorConfig(lr=0.3, epochs=30, seed=0))
        b0 = profiler.buckets(stream, n0)
        head.fit(base, b0, stream[1:])
        fitted_logits = base + head.W[b0]
        s4_cond = engine._score(n4, stream, stream, base_train_logits=fitted_logits, base_val_logits=fitted_logits)
        self.assertLess(s4_cond, 0.05)

    def test_joint_fit_factors_solves_additive_two_feature_target(self) -> None:
        rng = np.random.default_rng(11)
        n, v = 600, 5
        b1 = rng.integers(0, 3, size=n)
        b2 = rng.integers(0, 3, size=n)
        targets = ((b1 + b2) % 4) + 1
        base = np.zeros((n, v), dtype=np.float32)
        f1 = SparseFeatureFactorHead(v, 3)
        f2 = SparseFeatureFactorHead(v, 3)
        joint_fit_factors(base, [f1, f2], [b1, b2], targets, FeatureFactorConfig(lr=0.1, epochs=15, batch_size=128, seed=0))
        logits = base + f1.W[b1] + f2.W[b2]
        acc = float(np.mean(logits.argmax(axis=1) == targets))
        self.assertGreater(acc, 0.65)

    def test_variable_length_shared_subject_t6b_solved_by_anchor_and_residual(self) -> None:
        tiers = {t["name"]: t for t in build_tiers(seed=7, include_variable_shared=True)}
        t6b = tiers["t6b_variable_shared_subject"]
        base_res = run_tier(
            t6b, seed=7, train_chars=3000, discovery_chars=800, val_chars=800, test_chars=800,
            max_primitive_proposals=4, composition_rounds=1, factor_epochs=4,
        )
        new_res = run_tier(
            t6b, seed=7, train_chars=3000, discovery_chars=800, val_chars=800, test_chars=800,
            max_primitive_proposals=6, composition_rounds=1, factor_epochs=4,
            include_symbol_classes=True, include_anchor_features=True,
            residual_scan=True, joint_refit=True, dedup_nmi=0.95,
        )
        # Anchor + residual discovery must strictly beat fixed-offset baseline on BOTH IID and held-out combo!
        self.assertLess(
            new_res["frozen_test"]["test_iid"]["deep"]["nll"],
            base_res["frozen_test"]["test_iid"]["deep"]["nll"] - 0.05,
        )
        self.assertLess(
            new_res["frozen_test"]["test_combo"]["deep"]["nll"],
            base_res["frozen_test"]["test_combo"]["deep"]["nll"] - 0.05,
        )
        # At least one self-discovered anchor feature must promote to active!
        self.assertTrue(
            any(fid.startswith("anchor_") for fid in new_res["accepted_ids"]),
            f"expected anchor feature in {new_res['accepted_ids']}",
        )

    def test_pre_content_gate_and_dedup_prevent_dead_candidate_budget_starvation(self) -> None:
        from core.arch import FeatureContentGate
        # Short repeating 3-token stream: offset_scan_11 is mostly valid on single stream,
        # so construct a stream where anchor_slot is 100% collapsed (token 4 never appears)
        # and verify pre_content_gate rejects collapsed candidates BEFORE spending top_k!
        stream = np.asarray([1, 2, 3] * 120, dtype=np.int64)
        lib = ContextFeatureLibrary(vocab_size=6)
        profiler = FeatureProfiler(lib, [str(i) for i in range(6)])
        engine = FeatureProposalEngine(
            lib, profiler,
            config=FeatureProposalConfig(
                max_offset=6,
                max_primitive_proposals=2,
                include_zero_offset=True,
                pre_content_gate=FeatureContentGate(),
                dedup_nmi=0.99,
            ),
        )
        props = engine.propose_primitives(stream, stream)
        selected = [p for p in props if p.selected]
        self.assertEqual(len(selected), 2)
        # Every selected candidate must pass content gate AND not be NMI-duplicate of another!
        for p in selected:
            self.assertIsNone(FeatureContentGate().check(profiler.audit(stream, p.node), None))
        # Redundant periodic echoes (e.g. offset_3 == offset_0) must be tagged redundant_partition.
        self.assertTrue(any(p.rejection_reason == "redundant_partition" for p in props))

    def test_conditional_score_is_robust_to_unseen_vocab_columns(self) -> None:
        # Vocab size 64, but stream only uses tokens 1..4 (60 unseen columns with positive base prob!).
        stream = np.asarray([1, 2, 3, 4] * 80, dtype=np.int64)
        lib = ContextFeatureLibrary(vocab_size=64)
        profiler = FeatureProfiler(lib, [str(i) for i in range(64)])
        engine = FeatureProposalEngine(lib, profiler, config=FeatureProposalConfig(include_zero_offset=True))
        base = np.zeros((len(stream) - 1, 64), dtype=np.float32)  # uniform over all 64 cols
        real_node = ContextFeatureNode("o0", "symbol_offset", {"offset": 0})
        dead_node = ContextFeatureNode("dead", "anchor_slot", {"anchor": 60, "occurrence": 1, "slot_offset": 1})
        s_real = engine._score(real_node, stream, stream, base_train_logits=base, base_val_logits=base)
        s_dead = engine._score(dead_node, stream, stream, base_train_logits=base, base_val_logits=base)
        # Dead constant feature must score 0.0 above constant bias; real feature strictly positive!
        self.assertAlmostEqual(s_dead, 0.0, places=5)
        self.assertGreater(s_real, 0.4)
        self.assertGreater(s_real, s_dead + 0.4)

    def test_support_shrinkage_preserves_supported_and_dampens_unseen_negative_flips(self) -> None:
        # Bucket 1 appears 20 times: 15x target=1, 1x target=2 (1-shot fluke), 0x target=3 (unseen!).
        # Base model assigns high prob to target=3 (0.25) and lower prob to target=1 (0.10).
        n, vocab = 200, 6
        buckets = np.zeros(n, dtype=np.int64)
        targets = np.full(n, 4, dtype=np.int64)
        buckets[:16] = 1
        targets[:15] = 1
        targets[15] = 2  # 1-shot fluke!
        base = np.zeros((n, vocab), dtype=np.float32)
        base[:, 3] = 1.2  # strong base preference for target=3
        cfg_raw = FeatureFactorConfig(lr=0.1, weight_decay=1e-4, epochs=12, batch_size=64, seed=0, support_shrinkage=0.0)
        cfg_shrunk = FeatureFactorConfig(lr=0.1, weight_decay=1e-4, epochs=12, batch_size=64, seed=0, support_shrinkage=8.0)
        f_raw = SparseFeatureFactorHead(vocab, 2, cfg_raw).fit(base, buckets, targets)
        f_shrunk = SparseFeatureFactorHead(vocab, 2, cfg_shrunk).fit(base, buckets, targets)
        # High-support positive (count=15, target=1) stays strongly positive (>50% of raw).
        self.assertGreater(float(f_shrunk.W[1, 1]), 0.5 * float(f_raw.W[1, 1]))
        # 1-shot fluke (count=1, target=2) is heavily dampened (1/9 = 11%).
        self.assertLess(abs(float(f_shrunk.W[1, 2])), 0.25 * max(abs(float(f_raw.W[1, 2])), 1e-3))
        # Unseen negative suppression (count=0, target=3) is strongly dampened toward 0!
        self.assertLess(abs(float(f_shrunk.W[1, 3])), 0.6 * abs(float(f_raw.W[1, 3])))


if __name__ == "__main__":
    unittest.main()
