"""Unit tests and numerical gradient checks for MemoryTreeQKV."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.memory_tree_qkv import (
    MemoryTreeQKV,
    MemoryTreeQKVConfig,
    segment_token_stream,
)
from core.arch.symbol_chunker import ChunkerConfig, UnsupervisedSymbolChunker


def _check_gradients(
    model: MemoryTreeQKV,
    examples,
    targets,
    *,
    eps: float = 1e-5,
    tol: float = 2e-4,
) -> float:
    batch = model._pack_batch(examples)
    _, cache = model._forward_batch(batch)
    _, grads = model._backward_batch(targets, cache)

    rng = np.random.default_rng(123)
    max_rel = 0.0
    for name, param in model.params.items():
        if name == "ptr_parent_w" and model.config.coarse_k > 0:
            continue
        flat_p = param.reshape(-1)
        flat_g = grads[name].reshape(-1)
        indices = (
            np.arange(len(flat_p))
            if len(flat_p) <= 8
            else rng.choice(len(flat_p), size=6, replace=False)
        )
        for idx in indices:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            probs_p, _ = model._forward_batch(batch)
            loss_p = float(-np.mean(np.log(np.maximum(probs_p[np.arange(len(targets)), targets], 1e-12))))

            flat_p[idx] = orig - eps
            probs_m, _ = model._forward_batch(batch)
            loss_m = float(-np.mean(np.log(np.maximum(probs_m[np.arange(len(targets)), targets], 1e-12))))

            flat_p[idx] = orig
            num_g = (loss_p - loss_m) / (2.0 * eps)
            ana_g = float(flat_g[idx])
            denom = max(abs(num_g), abs(ana_g), 1e-6)
            rel = abs(num_g - ana_g) / denom
            if abs(num_g - ana_g) > 1e-6:
                max_rel = max(max_rel, rel)
                if rel >= tol:
                    raise AssertionError(
                        f"Grad mismatch on {name}[{idx}]: analytic={ana_g:.6g} numeric={num_g:.6g} rel={rel:.3e}"
                    )
    return max_rel


class TestMemoryTreeQKV(unittest.TestCase):
    def _sample_batch(self):
        examples = [
            ([[1, 2, 3, 4], [5, 6, 7], [1, 8, 9]], [10, 1, 11]),
            ([[2, 3, 4], [5, 8, 6, 7]], [10, 5]),
        ]
        targets = np.array([9, 7], dtype=np.int64)
        return examples, targets

    def test_numerical_gradients_structured_asymmetric_multihop(self):
        examples, targets = self._sample_batch()
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            symmetric_qk=False, enable_pointer=False, seed=11,
        )
        model = MemoryTreeQKV(vocab_size=14, config=cfg)
        max_rel = _check_gradients(model, examples, targets)
        self.assertLess(max_rel, 2e-4)

    def test_numerical_gradients_with_leaf_pointer(self):
        examples, targets = self._sample_batch()
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            symmetric_qk=False, enable_pointer=True, coarse_k=0, seed=13,
        )
        model = MemoryTreeQKV(vocab_size=14, config=cfg)
        # Note: parent_rel is intentionally detached in ptr_scores; verify all params except parent_rel path
        # Check with parent_prior=0.0 first for exactness on all Wq/Wk/Wv/pointer params
        cfg0 = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            symmetric_qk=False, enable_pointer=True, coarse_k=0, parent_prior=0.0, seed=13,
        )
        model0 = MemoryTreeQKV(vocab_size=14, config=cfg0)
        max_rel = _check_gradients(model0, examples, targets)
        self.assertLess(max_rel, 2e-4)
        # Also verify exact numerical gradients for pointer_only=True (zero-shot leaf pointer mode)
        cfg_po = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            symmetric_qk=True, enable_pointer=True, pointer_only=True,
            coarse_k=0, parent_prior=0.0, seed=19,
        )
        m_po = MemoryTreeQKV(vocab_size=14, config=cfg_po)
        max_rel_po = _check_gradients(m_po, examples, targets)
        self.assertLess(max_rel_po, 2e-4)
        # Verify exact numerical gradients for joint vocab + 2-level tree pointer objective
        cfg_aux = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            symmetric_qk=True, enable_pointer=True, pointer_aux_weight=1.0,
            coarse_k=0, seed=23,
        )
        m_aux = MemoryTreeQKV(vocab_size=14, config=cfg_aux)
        batch_aux = m_aux._pack_batch(examples)
        _, c_aux = m_aux._forward_batch(batch_aux)
        _, g_aux = m_aux._backward_batch(targets, c_aux)
        for name in ("Wq_tree", "Wq_ptr", "Wk_ptr", "W_out", "Wq_0"):
            flat_p = m_aux.params[name].reshape(-1)
            flat_g = g_aux[name].reshape(-1)
            for idx in (0, min(3, len(flat_p) - 1)):
                orig = flat_p[idx]
                flat_p[idx] = orig + 1e-5
                _, cp = m_aux._forward_batch(batch_aux)
                lp, _ = m_aux._backward_batch(targets, cp)
                flat_p[idx] = orig - 1e-5
                _, cm = m_aux._forward_batch(batch_aux)
                lm, _ = m_aux._backward_batch(targets, cm)
                flat_p[idx] = orig
                num_g = (lp - lm) / 2e-5
                ana_g = float(flat_g[idx])
                if abs(num_g - ana_g) > 1e-6:
                    self.assertLess(abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6), 2e-4)
        # Ensure parent_prior > 0 and coarse_k > 0 run forward+backward cleanly with finite gradients
        for ck in (0, 2):
            cfg_ck = MemoryTreeQKVConfig(
                dim=8, num_heads=2, num_hops=2, passage_mode="structured",
                symmetric_qk=False, enable_pointer=True, coarse_k=ck, parent_prior=1.0, seed=13,
            )
            m_ck = MemoryTreeQKV(vocab_size=14, config=cfg_ck)
            batch = m_ck._pack_batch(examples)
            probs, cache = m_ck._forward_batch(batch)
            loss, grads = m_ck._backward_batch(targets, cache)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6))
            for g in grads.values():
                self.assertTrue(np.all(np.isfinite(g)))

    def test_document_local_attn_and_3level_section_gradients_and_causality(self):
        doc_tokens = [1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 2, 9, 1, 4, 5, 9, 3, 6, 7]
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, boundary_ids=(9,),
            max_segment_len=8, enable_prev_link=True, enable_local_attn=True,
            symmetric_qk=True, enable_pointer=True, section_size=2,
            section_prior=0.5, seed=43,
        )
        m = MemoryTreeQKV(vocab_size=12, config=cfg)
        doc = m._prepare_document(doc_tokens)
        assert doc is not None
        probs_a, cache = m._forward_document(doc)
        _, grads = m._backward_document(cache)

        # Strict causality: mutating future tokens (t >= 10) NEVER changes probs for t < 10
        doc_mut = list(doc_tokens)
        doc_mut[10:] = [8, 9, 7, 7, 7, 9, 8, 8, 8]
        probs_b, _ = m.predict_document_probs(doc_mut)
        self.assertTrue(
            np.allclose(probs_a[:10], probs_b[:10], atol=1e-12),
            f"Causality leak in document local+3level mode: max_diff={np.max(np.abs(probs_a[:10]-probs_b[:10]))}",
        )

        # Numerical gradient check across all new paths (local_attn + 3-level section + prev_link + pointer)
        eps = 1e-5
        for name in ("E", "Wq_0", "Wv_0", "loc_rec_0", "rec_0", "W_sec", "w_sec_sal", "W_prev_u", "Wq_tree"):
            fp = m.params[name].reshape(-1)
            fg = grads[name].reshape(-1)
            for idx in (0, min(3, len(fp) - 1)):
                orig = fp[idx]
                fp[idx] = orig + eps
                _, cp = m._forward_document(doc)
                lp, _ = m._backward_document(cp)
                fp[idx] = orig - eps
                _, cm = m._forward_document(doc)
                lm, _ = m._backward_document(cm)
                fp[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(fg[idx])
                if abs(num_g - ana_g) > 1e-6:
                    rel = abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6)
                    self.assertLess(rel, 2e-4, f"Grad mismatch on {name}[{idx}]: {ana_g} vs {num_g}")

        # Verify section_k hard pruning at inference returns valid probabilities
        probs_sk, _ = m.predict_document_probs(doc_tokens, section_k=1)
        self.assertTrue(np.allclose(probs_sk.sum(axis=-1), 1.0, atol=1e-6))

    def test_float32_and_multithreaded_fit_documents_determinism(self):
        docs = [
            [1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 2, 9, 1, 4, 5],
            [2, 3, 4, 9, 5, 6, 7, 9, 1, 2, 3, 9, 6, 7, 8],
            [3, 4, 5, 9, 6, 7, 8, 9, 2, 3, 4, 9, 1, 5, 6],
            [4, 5, 6, 9, 7, 8, 1, 9, 3, 4, 5, 9, 2, 6, 7],
        ]
        cfg = MemoryTreeQKVConfig(
            dim=16, num_heads=2, num_hops=2, boundary_ids=(9,),
            max_segment_len=8, enable_prev_link=True, enable_local_attn=True,
            symmetric_qk=True, enable_pointer=True, section_size=2,
            dtype="float32", seed=51,
        )
        m1 = MemoryTreeQKV(vocab_size=12, config=cfg)
        m4 = MemoryTreeQKV(vocab_size=12, config=cfg)
        h1 = m1.fit_documents(docs, epochs=3, docs_per_step=4, num_workers=1, seed=51)
        h4 = m4.fit_documents(docs, epochs=3, docs_per_step=4, num_workers=4, seed=51)
        self.assertEqual(m1.params["E"].dtype, np.float32)
        self.assertTrue(np.allclose(h1, h4, atol=1e-6))
        for k in m1.params:
            self.assertTrue(
                np.allclose(m1.params[k], m4.params[k], atol=1e-6),
                f"Worker determinism mismatch on {k}",
            )
        # Verify sampler helper (including bigram/trigram repetition guard)
        tok = MemoryTreeQKV.sample_next_token(
            np.array([0.8, 0.1, 0.1]), recent_tokens=[1], temperature=0.8, top_p=0.9,
            repetition_penalty=1.5, ban_zero=True, rng=np.random.default_rng(7),
        )
        self.assertIn(tok, (1, 2))
        tok_bi = MemoryTreeQKV.sample_next_token(
            np.array([0.0, 0.0, 0.65, 0.35]), recent_tokens=[1, 2, 3, 1],
            temperature=0.0, repetition_penalty=1.0, bigram_penalty=3.0, ban_zero=True,
        )
        self.assertEqual(tok_bi, 3)

    def test_numerical_gradients_prev_passage_link(self):
        examples, targets = self._sample_batch()
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            enable_prev_link=True, symmetric_qk=True, enable_pointer=True,
            pointer_only=True, seed=29,
        )
        model = MemoryTreeQKV(vocab_size=14, config=cfg)
        max_rel = _check_gradients(model, examples, targets)
        self.assertLess(max_rel, 2e-4)
        graph = model.build_memory_graph(examples[0][0])
        passage_nodes = [n for n in graph.nodes if n.kind == "passage"]
        self.assertEqual(len(passage_nodes), 3)
        self.assertEqual(passage_nodes[0].links, [])
        self.assertEqual(passage_nodes[1].links, [("previous", passage_nodes[0].id)])
        self.assertEqual(passage_nodes[2].links, [("previous", passage_nodes[1].id)])

    def test_numerical_gradients_symmetric_and_mean_modes(self):
        examples, targets = self._sample_batch()
        for sym, mode in ((True, "structured"), (False, "mean")):
            cfg = MemoryTreeQKVConfig(
                dim=8, num_heads=2, num_hops=2, passage_mode=mode,
                symmetric_qk=sym, enable_pointer=False, seed=17,
            )
            model = MemoryTreeQKV(vocab_size=14, config=cfg)
            max_rel = _check_gradients(model, examples, targets)
            self.assertLess(max_rel, 2e-4)

    def test_build_memory_graph_and_trace_example(self):
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, enable_pointer=True, seed=5,
        )
        model = MemoryTreeQKV(vocab_size=16, config=cfg)
        passages = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
        graph = model.build_memory_graph(passages, episode=2)
        summary = graph.summary()
        self.assertEqual(summary["kinds"]["passage"], 3)
        self.assertEqual(summary["kinds"]["frame"], 9)
        self.assertIn("content", summary["spaces"])
        self.assertIn("entity", summary["spaces"])
        # Coarse-to-fine MemoryGraph.query_tree works directly on materialized tree
        q_vec = graph.nodes[0].keys.get("hidden")
        hits = graph.query_tree(q_vec, space="hidden", coarse_k=2, leaf_k=3)
        self.assertGreater(len(hits), 0)
        trace = model.trace_example(passages, [10, 1])
        self.assertEqual(len(trace["hops"]), 2)
        self.assertIsNotNone(trace["pointer"])
        self.assertAlmostEqual(float(trace["probs"].sum()), 1.0, places=5)

    def test_segment_token_stream(self):
        segs = segment_token_stream([1, 2, 9, 3, 4, 5, 9, 6, 7], boundary_ids=(9,))
        self.assertEqual([s.tolist() for s in segs], [[1, 2, 9], [3, 4, 5, 9], [6, 7]])
        segs_chunk = segment_token_stream([1, 2, 3, 4, 5], boundary_ids=(), chunk_size=2)
        self.assertEqual([s.tolist() for s in segs_chunk], [[1, 2], [3, 4], [5]])

    def test_learns_two_hop_relational_chain(self):
        # Synthetic 2-hop: A->B, B->C (with distractors); train with natural 1-hop+2-hop mix,
        # evaluate strictly on pure held-out 2-hop queries (A -> C), and verify 1-hop model fails.
        rng = np.random.default_rng(42)

        def make_data(n, *, include_1hop: bool):
            out = []
            for _ in range(n):
                a_perm = rng.permutation([1, 2, 3, 4])
                b_perm = rng.permutation([5, 6, 7, 8])
                c_perm = rng.permutation([9, 10, 11, 12])
                passages = []
                for k in range(3):
                    passages.append([int(a_perm[k]), 13, int(b_perm[k])])
                    passages.append([int(b_perm[k]), 14, int(c_perm[k])])
                rng.shuffle(passages)
                q_idx = int(rng.integers(0, 3))
                r = rng.random()
                if include_1hop and r < 0.25:
                    out.append((passages, [15, int(b_perm[q_idx])], int(c_perm[q_idx])))
                elif include_1hop and r < 0.50:
                    out.append((passages, [16, int(a_perm[q_idx])], int(b_perm[q_idx])))
                else:
                    out.append((passages, [15, int(a_perm[q_idx])], int(c_perm[q_idx])))
            return out

        train_data = make_data(800, include_1hop=True)
        test_2hop = make_data(150, include_1hop=False)

        cfg2 = MemoryTreeQKVConfig(
            dim=24, num_heads=2, num_hops=2, lr=0.004, weight_decay=1e-4, seed=7,
        )
        m2 = MemoryTreeQKV(vocab_size=17, config=cfg2)
        m2.fit_examples(train_data, epochs=40, batch_size=32)
        acc2 = float(np.mean(
            m2.predict_examples([(p, q) for p, q, _ in test_2hop]).argmax(axis=-1)
            == np.array([y for _, _, y in test_2hop])
        ))
        self.assertGreater(acc2, 0.95, f"2-hop accuracy too low: {acc2:.3f}")

        cfg1 = MemoryTreeQKVConfig(
            dim=24, num_heads=2, num_hops=1, lr=0.004, weight_decay=1e-4, seed=7,
        )
        m1 = MemoryTreeQKV(vocab_size=17, config=cfg1)
        m1.fit_examples(train_data, epochs=40, batch_size=32)
        acc1 = float(np.mean(
            m1.predict_examples([(p, q) for p, q, _ in test_2hop]).argmax(axis=-1)
            == np.array([y for _, _, y in test_2hop])
        ))
        self.assertLess(acc1, 0.60, f"1-hop model should not solve strict 2-hop: {acc1:.3f}")
        self.assertGreater(acc2 - acc1, 0.40, f"2-hop advantage too small: {acc2:.3f} vs {acc1:.3f}")

    def test_document_shared_kv_matches_batch_and_gradients(self):
        # Verify exact numerical equivalence between shared-KV document rollout and
        # per-position _forward_batch, plus exact analytic gradients with base_logits + prev_link + pointer!
        doc_tokens = [1, 2, 3, 9, 4, 5, 6, 9, 7, 8, 2, 9, 1, 4, 5]
        rng = np.random.default_rng(31)
        base_logits = rng.normal(0.0, 0.5, (len(doc_tokens) - 1, 12))

        for enable_ptr, aux_w in ((False, 0.0), (True, 0.0), (True, 0.5)):
            cfg = MemoryTreeQKVConfig(
                dim=8, num_heads=2, num_hops=2, boundary_ids=(9,),
                max_segment_len=8, passage_mode="structured",
                enable_prev_link=True, symmetric_qk=True,
                enable_pointer=enable_ptr, pointer_aux_weight=aux_w,
                residual_zero_init=False, seed=31,
            )
            m = MemoryTreeQKV(vocab_size=12, config=cfg)
            doc = m._prepare_document(doc_tokens, base_logits=None)
            assert doc is not None
            doc_probs, _ = m._forward_document(doc)

            # Build per-position examples via _forward_batch and assert exact agreement
            segs = segment_token_stream(doc_tokens, boundary_ids=(9,))
            per_pos_ex = []
            for p_idx, seg in enumerate(segs):
                prior = [s.tolist() for s in segs[:p_idx]]
                for loc in range(len(seg)):
                    if p_idx == len(segs) - 1 and loc == len(seg) - 1:
                        continue
                    per_pos_ex.append((prior, seg[: loc + 1].tolist()))
            batch_probs = m.predict_examples(per_pos_ex)
            self.assertTrue(
                np.allclose(doc_probs, batch_probs, atol=1e-10),
                f"Shared-KV mismatch (ptr={enable_ptr}): max_diff={np.max(np.abs(doc_probs - batch_probs))}",
            )

            # Numerical gradient check WITH residual base_logits!
            doc_res = m._prepare_document(doc_tokens, base_logits=base_logits)
            assert doc_res is not None
            _, cache = m._forward_document(doc_res)
            _, grads = m._backward_document(cache)
            eps = 1e-5
            for name in ("E", "W_prev_u", "W_prev_gc", "Wq_0", "W_out", "Wq_tree", "Wq_ptr"):
                if name not in m.params:
                    continue
                fp = m.params[name].reshape(-1)
                fg = grads[name].reshape(-1)
                for idx in (0, min(5, len(fp) - 1)):
                    orig = fp[idx]
                    fp[idx] = orig + eps
                    _, cp = m._forward_document(doc_res)
                    lp, _ = m._backward_document(cp)
                    fp[idx] = orig - eps
                    _, cm = m._forward_document(doc_res)
                    lm, _ = m._backward_document(cm)
                    fp[idx] = orig
                    num_g = (lp - lm) / (2.0 * eps)
                    ana_g = float(fg[idx])
                    if abs(num_g - ana_g) > 1e-6:
                        rel = abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6)
                        self.assertLess(rel, 2e-4, f"Doc grad mismatch on {name}[{idx}] (ptr={enable_ptr}, aux={aux_w}): {ana_g} vs {num_g}")

    def test_unsupervised_symbol_chunker_roundtrip_and_compression(self):
        # Repeated pattern [1, 2, 3] and [4, 5] should merge deterministically and decode losslessly
        streams = [
            [1, 2, 3, 6, 4, 5, 7, 1, 2, 3, 4, 5, 6] * 3,
            [4, 5, 1, 2, 3, 8, 4, 5, 1, 2, 3] * 3,
        ]
        chunker = UnsupervisedSymbolChunker(
            base_vocab_size=10,
            config=ChunkerConfig(max_merges=8, min_pair_count=4, max_chunk_len=3, stop_ids=(6, 7)),
        ).fit(streams).freeze()
        self.assertGreater(chunker.vocab_size, 10)
        encoded = chunker.encode(streams[0])
        self.assertLess(len(encoded), len(streams[0]))
        decoded = chunker.decode(encoded)
        self.assertEqual(decoded.tolist(), streams[0])
        # Stop IDs never merge with neighbors
        for cid in range(10, chunker.vocab_size):
            self.assertNotIn(6, chunker.id_to_atoms[cid])
            self.assertNotIn(7, chunker.id_to_atoms[cid])

        # Verify causal_suffix_chunks is strictly causal (mutating future never changes past)
        s_a = [1, 2, 3, 6, 4, 5, 7, 1, 2, 3]
        s_b = [1, 2, 3, 6, 4, 5, 7, 9, 9, 9]
        ca = chunker.causal_suffix_chunks(s_a)
        cb = chunker.causal_suffix_chunks(s_b)
        self.assertEqual(ca[:7].tolist(), cb[:7].tolist())
        self.assertGreater(int(ca[2]), 0)  # chunk [1,2,3] ends at t=2

    def test_three_level_section_tree_gradients_and_memory_graph(self):
        examples = [
            ([[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 3, 4], [5, 6, 7]], [10, 1]),
            ([[2, 3, 4], [5, 6, 7], [8, 9, 1], [3, 4, 5]], [10, 5]),
        ]
        targets = np.array([7, 4], dtype=np.int64)
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, passage_mode="structured",
            enable_prev_link=True, symmetric_qk=True, enable_pointer=True,
            pointer_only=True, section_size=2, section_k=0, section_prior=0.5, seed=37,
        )
        m = MemoryTreeQKV(vocab_size=12, config=cfg)
        max_rel = _check_gradients(m, examples, targets)
        self.assertLess(max_rel, 2e-4)

        # Verify 3-level MemoryGraph materialization (Section=2 -> Passage=1 -> Frame=0)
        graph = m.build_memory_graph(examples[0][0])
        summary = graph.summary()
        self.assertEqual(summary["kinds"]["section"], 3)
        self.assertEqual(summary["kinds"]["passage"], 5)
        self.assertEqual(summary["kinds"]["frame"], 15)
        self.assertEqual(set(summary["levels"].keys()), {0, 1, 2})

        # Verify section_k hard pruning at inference returns valid probabilities
        probs_k = m.predict_examples(examples, section_k=1)
        self.assertTrue(np.allclose(probs_k.sum(axis=-1), 1.0, atol=1e-6))

    def test_chunk_augmented_document_gradients(self):
        doc_tokens = [1, 2, 3, 9, 4, 5, 6, 9, 1, 2, 3, 4, 5]
        chunk_ids = [0, 1, 2, 0, 0, 3, 0, 0, 0, 1, 2, 0, 3]
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, boundary_ids=(9,),
            max_segment_len=8, enable_prev_link=True, symmetric_qk=True,
            chunk_vocab_size=5, seed=41,
        )
        m = MemoryTreeQKV(vocab_size=12, config=cfg)
        # Non-zero E_chunk for gradient check
        m.params["E_chunk"] = np.random.default_rng(41).normal(0.0, 0.2, (5, 8))
        doc = m._prepare_document(doc_tokens, chunk_ids=chunk_ids)
        assert doc is not None
        _, cache = m._forward_document(doc)
        _, grads = m._backward_document(cache)
        self.assertTrue(np.allclose(grads["E_chunk"][0], 0.0))
        eps = 1e-5
        for idx in (8, 17, 25):  # rows 1, 2, 3 of E_chunk
            fp = m.params["E_chunk"].reshape(-1)
            fg = grads["E_chunk"].reshape(-1)
            orig = fp[idx]
            fp[idx] = orig + eps
            _, cp = m._forward_document(doc)
            lp, _ = m._backward_document(cp)
            fp[idx] = orig - eps
            _, cm = m._forward_document(doc)
            lm, _ = m._backward_document(cm)
            fp[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(fg[idx])
            if abs(num_g - ana_g) > 1e-6:
                self.assertLess(abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6), 2e-4)

    def test_contextual_symbol_full_integration_with_rc_tree_and_copy(self):
        from core.arch import build_symbol_world
        from core.arch.context_copy import ContextCopyConfig, ContextCopyHead
        from core.arch.context_features import ContextFeatureConfig
        from core.arch.contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel
        from core.arch.verified_memory import VerifiedMemoryConfig

        vocab = ["<UNK>", "a", "b", "c", "d", "e", "."]
        doc = [1, 2, 3, 6, 4, 5, 1, 6, 2, 3, 4, 6, 1, 2, 5, 6, 3, 4, 5]
        rc = build_symbol_world(vocab, hidden_dim=16, batch_size=8, seed=3, propagation="conditional")
        rc.fit_stream(doc * 6, epochs=1, stream_chunks=2, window_steps=32)

        tree_cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, boundary_ids=(6,),
            max_segment_len=6, chunk_size=6, enable_prev_link=True,
            enable_local_attn=True, section_size=2, section_prior=0.5,
            enable_pointer=True, residual_zero_init=False, seed=11,
        )
        tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
        base_logits = np.random.default_rng(11).normal(0.0, 0.3, (len(doc) - 1, len(vocab)))
        doc_probs, q_pos = tree.predict_document_probs(doc, base_logits=base_logits)
        for pos in (0, 3, 7, 11, len(doc) - 2):
            idx = int(np.where(q_pos == pos)[0][0])
            step_p = tree.predict_next_probs(doc[: pos + 1], base_logits=base_logits[pos])
            self.assertTrue(
                np.allclose(step_p, doc_probs[idx], atol=1e-11),
                f"predict_next_probs mismatch at pos={pos}: max diff={np.max(np.abs(step_p - doc_probs[idx]))}",
            )

        copy_head = ContextCopyHead(
            vocab, ContextCopyConfig(suffix_orders=(1, 2), max_window=32, include_anchor_copy=False),
        )
        base_wrapper = ContextualSymbolModel(
            rc,
            ContextualSymbolConfig(
                context=ContextFeatureConfig(orders=(2, 3), boundary_ids=(6,)),
                memory=VerifiedMemoryConfig(weight=0.0),
                context_weight=0.25,
            ),
        )
        base_wrapper.context_features.fit(doc * 4)
        base_p = base_wrapper.predict_stream(doc)

        full_wrapper = ContextualSymbolModel(
            rc,
            base_wrapper.config,
            memory_tree=tree,
            copy_head=copy_head,
        )
        full_wrapper.context_features = base_wrapper.context_features
        # Disabling tree & copy must match legacy wrapper bit-for-bit
        legacy_p = full_wrapper.predict_stream(doc, use_memory_tree=False, use_copy_head=False)
        self.assertTrue(np.allclose(legacy_p, base_p, atol=1e-7))

        # Full integrated stream evaluation & autoregressive generation work cleanly
        full_metrics = full_wrapper.evaluate_stream(doc)
        self.assertTrue(np.isfinite(full_metrics["nll"]))
        gen = full_wrapper.generate(doc[:8], length=10, temperature=0.8, seed=7)
        self.assertEqual(len(gen), 10)
        self.assertTrue(all(1 <= t < len(vocab) for t in gen))

    def test_symbol_world_fit_documents_cpu_and_gpu_parity(self):
        from core.arch import build_symbol_world

        vocab = ["<UNK>", "a", "b", "c", "d", "e", "."]
        docs = [
            [1, 2, 3, 6, 4, 5, 1, 2, 3],
            [4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2],
            [2, 3, 4, 5, 6, 1, 2, 3],
        ] * 4
        m_cpu = build_symbol_world(vocab, hidden_dim=16, batch_size=16, seed=5, propagation="conditional", use_gpu=False)
        m_cpu.fit_documents(docs, epochs=2, group_size=4, window_steps=8)
        expected_toks = sum(len(d) - 1 for d in docs) * 2
        self.assertEqual(m_cpu.total_tokens_trained, expected_toks)
        self.assertTrue(np.isfinite(m_cpu.last_loss))

        m_gpu = build_symbol_world(vocab, hidden_dim=16, batch_size=16, seed=5, propagation="conditional", use_gpu=True)
        m_gpu.fit_documents(docs, epochs=2, group_size=4, window_steps=8)
        self.assertEqual(m_gpu.total_tokens_trained, expected_toks)
        self.assertLess(abs(m_gpu.last_loss - m_cpu.last_loss), 5e-2)

    def test_symbol_world_fit_documents_mixed_shuffle_pool(self):
        from core.arch import build_symbol_world

        vocab = ["<UNK>", "a", "b", "c", "d", "e", "."]
        # Heterogeneous document lengths (short 5-char + long 30-char)
        short_docs = [[1, 2, 3, 4, 6], [4, 5, 1, 2, 6]] * 8
        long_docs = [[1, 2, 3, 6, 4, 5, 1, 6, 2, 3, 4, 6, 5, 1, 2, 6, 3, 4, 5, 6, 1, 2, 3, 6, 4, 5]] * 4
        docs = short_docs + long_docs
        expected_toks = sum(len(d) - 1 for d in docs) * 2

        for use_gpu in (False, True):
            m = build_symbol_world(
                vocab, hidden_dim=16, batch_size=16, seed=9,
                propagation="conditional", use_gpu=use_gpu,
            )
            m.fit_documents(
                docs, epochs=2, group_size=4, window_steps=8,
                shuffle_pool=64, interleave_groups=4,
            )
            self.assertEqual(m.total_tokens_trained, expected_toks)
            self.assertTrue(np.isfinite(m.last_loss))

    def test_memory_tree_bypass_empty_memory_zero_delta_and_gradients(self):
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, boundary_ids=(6,),
            max_segment_len=8, chunk_size=8, enable_prev_link=True,
            enable_local_attn=False, symmetric_qk=True, enable_pointer=True,
            bypass_empty_memory=True, seed=19,
        )
        m = MemoryTreeQKV(vocab_size=8, config=cfg)
        # Non-zero W_out / b_out so any leak would immediately show up!
        rng = np.random.default_rng(19)
        m.params["W_out"] = rng.normal(0.0, 0.5, m.params["W_out"].shape)
        m.params["b_out"] = rng.normal(0.0, 0.5, m.params["b_out"].shape)

        # 1. Single-passage document: zero prior passages -> exact softmax(base_logits)
        single = [1, 2, 3, 4, 5]
        base_single = rng.normal(0.0, 0.4, (len(single) - 1, 8))
        p_single, q_pos = m.predict_document_probs(single, base_logits=base_single)
        exp_b = np.exp(base_single - base_single.max(axis=-1, keepdims=True))
        expected = exp_b / exp_b.sum(axis=-1, keepdims=True)
        self.assertTrue(np.allclose(p_single, expected[q_pos], atol=1e-12))

        # 2. Multi-passage document: first passage exact bypass, later passages exact gradients
        multi = [1, 2, 3, 6, 4, 5, 1, 6, 2, 3, 4]
        base_multi = rng.normal(0.0, 0.4, (len(multi) - 1, 8))
        doc = m._prepare_document(multi, base_logits=base_multi)
        assert doc is not None
        probs, cache = m._forward_document(doc)
        loss, grads = m._backward_document(cache)
        self.assertTrue(np.isfinite(loss))
        # First 4 positions belong to segment 0 -> exact base softmax
        seg0 = doc["q_seg"] == 0
        exp_m = np.exp(base_multi - base_multi.max(axis=-1, keepdims=True))
        exp_m /= exp_m.sum(axis=-1, keepdims=True)
        self.assertTrue(np.allclose(probs[seg0], exp_m[doc["q_pos"][seg0]], atol=1e-12))

        eps = 1e-5
        for pname in ("W_out", "b_out", "Wq_0", "Wq_tree", "w_ptr_gate"):
            arr = m.params[pname].reshape(-1)
            g_arr = grads[pname].reshape(-1)
            for idx in range(min(3, len(arr))):
                orig = arr[idx]
                arr[idx] = orig + eps
                _, cp = m._forward_document(doc)
                lp, _ = m._backward_document(cp)
                arr[idx] = orig - eps
                _, cm = m._forward_document(doc)
                lm, _ = m._backward_document(cm)
                arr[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(g_arr[idx])
                if abs(num_g - ana_g) > 1e-6:
                    self.assertLess(
                        abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6),
                        2e-4,
                        f"grad mismatch on {pname}[{idx}]: num={num_g} ana={ana_g}",
                    )

    def test_contextual_symbol_entropy_gated_context(self):
        from core.arch import build_symbol_world
        from core.arch.context_features import ContextFeatureConfig
        from core.arch.contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel
        from core.arch.verified_memory import VerifiedMemoryConfig

        vocab = ["<UNK>", "a", "b", "c", "d", "."]
        doc = [1, 2, 3, 5, 4, 1, 2, 5, 3, 4, 1]
        rc = build_symbol_world(vocab, hidden_dim=12, batch_size=8, seed=3, propagation="conditional")
        rc.fit_stream(doc * 6, epochs=1, stream_chunks=2, window_steps=16)

        w_gated = ContextualSymbolModel(
            rc,
            ContextualSymbolConfig(
                context=ContextFeatureConfig(orders=(2, 3), boundary_ids=(5,)),
                memory=VerifiedMemoryConfig(weight=0.0),
                context_weight=0.35,
                context_entropy_scale=2.0,
            ),
        )
        w_gated.context_features.fit(doc * 4)
        p_stream = w_gated.predict_stream(doc)
        self.assertEqual(p_stream.shape, (len(doc) - 1, len(vocab)))
        self.assertTrue(np.allclose(p_stream.sum(axis=-1), 1.0, atol=1e-5))
        gen = w_gated.generate(doc[:5], length=8, temperature=0.8, seed=4)
        self.assertEqual(len(gen), 8)

    def test_deep_local_layers_strict_causality_gradients_and_next_step_parity(self):
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=3, boundary_ids=(7,),
            max_segment_len=6, chunk_size=6, enable_prev_link=True,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            symmetric_qk=False, section_size=2, section_prior=0.5,
            enable_pointer=True, seed=29,
        )
        m = MemoryTreeQKV(vocab_size=10, config=cfg)
        doc_tokens = [1, 2, 3, 7, 4, 5, 6, 7, 2, 3, 4, 7, 5, 1, 2, 3, 4]
        p_full, q_pos = m.predict_document_probs(doc_tokens)

        # 1. Strict causality: mutating future tokens must NOT change earlier predictions (< 1e-12)
        mut = list(doc_tokens)
        mut[14] = 8
        mut[15] = 9
        p_mut, _ = m.predict_document_probs(mut)
        earlier = q_pos < 14
        self.assertTrue(np.allclose(p_full[earlier], p_mut[earlier], atol=1e-12))

        # 2. predict_next_probs must match predict_document_probs bit-for-bit across positions
        for pos in (0, 2, 5, 10, 15):
            idx = int(np.where(q_pos == pos)[0][0])
            p_step = m.predict_next_probs(doc_tokens[: pos + 1])
            self.assertTrue(
                np.allclose(p_step, p_full[idx], atol=1e-11),
                f"deep_local predict_next_probs mismatch at pos={pos}: {np.max(np.abs(p_step - p_full[idx]))}",
            )

        # 3. Exact numerical gradient check across multi-layer deep local + tree weights
        doc = m._prepare_document(doc_tokens)
        assert doc is not None
        _, cache = m._forward_document(doc)
        loss, grads = m._backward_document(cache)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-5
        for pname in ("E", "Wq_0", "Wv_0", "Wq_1", "Wv_1", "Wq_2", "loc_rec_1", "W_sec", "W_prev_u", "Wq_tree"):
            arr = m.params[pname].reshape(-1)
            g_arr = grads[pname].reshape(-1)
            for idx in range(min(3, len(arr))):
                orig = arr[idx]
                arr[idx] = orig + eps
                _, cp = m._forward_document(doc)
                lp, _ = m._backward_document(cp)
                arr[idx] = orig - eps
                _, cm = m._forward_document(doc)
                lm, _ = m._backward_document(cm)
                arr[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(g_arr[idx])
                if abs(num_g - ana_g) > 1e-6:
                    self.assertLess(
                        abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6),
                        2e-4,
                        f"deep_local grad mismatch on {pname}[{idx}]: num={num_g} ana={ana_g}",
                    )

    def test_memory_tree_gpu_trainer_exact_cpu_parity(self):
        import copy
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer

        trainer = get_memory_tree_gpu_trainer()
        if trainer is None:
            self.skipTest("OpenCL GPU not available")

        docs = [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            [5, 4, 3, 2, 1, 6, 7, 8, 9, 10, 11, 12],
            [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
        ]
        variants = [
            ("bare_0hop", dict(num_hops=0, enable_local_attn=False, section_size=0, enable_prev_link=False)),
            ("1hop_prevlink", dict(num_hops=1, enable_local_attn=False, section_size=0, enable_prev_link=True)),
            ("1hop_sec", dict(num_hops=1, enable_local_attn=False, section_size=2, enable_prev_link=False)),
            (
                "full_3hop_deep_all",
                dict(
                    num_hops=3, enable_local_attn=True, include_prev_leaves=True,
                    deep_local_layers=True, section_size=2, enable_prev_link=True,
                    shared_tree_kv=True,
                ),
            ),
            (
                "full_3hop_sym",
                dict(
                    num_hops=3, enable_local_attn=True, include_prev_leaves=True,
                    deep_local_layers=True, section_size=2, enable_prev_link=True,
                    symmetric_qk=True,
                ),
            ),
            (
                "full_2hop_pointer",
                dict(
                    num_hops=2, enable_local_attn=True, include_prev_leaves=True,
                    deep_local_layers=True, section_size=2, enable_prev_link=True,
                    enable_pointer=True, symmetric_qk=False,
                ),
            ),
        ]
        for label, kw in variants:
            cfg = MemoryTreeQKVConfig(
                dim=16, num_heads=2, max_segment_len=4,
                enable_pointer=kw.pop("enable_pointer", False),
                weight_decay=0.0, lr=0.002, grad_clip=100.0, seed=42, **kw,
            )
            m_cpu = MemoryTreeQKV(vocab_size=32, config=cfg)
            m_gpu = copy.deepcopy(m_cpu)
            h_cpu = m_cpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=False, use_gpu=False)
            h_gpu = m_gpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=False, use_gpu=True)
            self.assertLess(
                abs(h_cpu[0] - h_gpu[0]), 1e-5,
                f"GPU loss mismatch on {label}: cpu={h_cpu[0]} gpu={h_gpu[0]}",
            )
            for pname in m_cpu.params:
                # After 1 Adam step from zero state, _m[k] = 0.1 * grad[k]
                grad_diff = float(np.max(np.abs(m_cpu._m[pname] - m_gpu._m[pname]))) * 10.0
                self.assertLess(
                    grad_diff, 1e-4,
                    f"GPU grad mismatch on {label}.{pname}: max_diff={grad_diff:.3e}",
                )

    def test_dropout_numerical_gradient_and_deterministic_inference(self) -> None:
        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, max_segment_len=4,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=2, enable_prev_link=True, dropout=0.25, seed=13,
        )
        m = MemoryTreeQKV(vocab_size=12, config=cfg)
        doc_toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4]
        doc = m._prepare_document(doc_toks)
        assert doc is not None

        # 1. Exact numerical gradient with fixed dropout mask seed
        _, cache = m._forward_document(doc, dropout_rng=np.random.default_rng(99))
        _, grads = m._backward_document(cache)
        eps = 1e-6
        for pname in ("Wo_0", "W2_0", "Wo_1", "W2_1", "Wq_1", "W1_1"):
            arr = m.params[pname]
            orig = float(arr[0, 0])
            arr[0, 0] = orig + eps
            _, c_p = m._forward_document(doc, dropout_rng=np.random.default_rng(99))
            l_p, _ = m._backward_document(c_p)
            arr[0, 0] = orig - eps
            _, c_m = m._forward_document(doc, dropout_rng=np.random.default_rng(99))
            l_m, _ = m._backward_document(c_m)
            arr[0, 0] = orig
            num_g = (l_p - l_m) / (2.0 * eps)
            ana_g = float(grads[pname][0, 0])
            self.assertLess(abs(num_g - ana_g), 1e-5, f"Dropout grad mismatch on {pname}: num={num_g}, ana={ana_g}")

        # 2. Inference must be strictly deterministic and unaffected by dropout > 0
        p1, _ = m.predict_document_probs(doc_toks)
        p2, _ = m.predict_document_probs(doc_toks)
        np.testing.assert_array_equal(p1, p2)

    def test_gpu_global_norm_clip_parity_and_dropout_warmup(self) -> None:
        import copy
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer

        if get_memory_tree_gpu_trainer() is None:
            self.skipTest("OpenCL GPU not available")

        rng = np.random.default_rng(2026)
        docs = [rng.integers(1, 24, size=int(rng.integers(10, 26)), dtype=np.int64) for _ in range(6)]
        # Tight grad_clip=0.05 forces global L2 norm clipping to engage on BOTH CPU & GPU!
        cfg = MemoryTreeQKVConfig(
            dim=16, num_heads=2, num_hops=2, max_segment_len=4,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=2, enable_prev_link=True, weight_decay=0.0,
            lr=0.003, grad_clip=0.05, seed=31,
        )
        m_cpu = MemoryTreeQKV(vocab_size=24, config=cfg)
        m_gpu = copy.deepcopy(m_cpu)
        h_cpu = m_cpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=True, warmup_steps=2, use_gpu=False)
        h_gpu = m_gpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=True, warmup_steps=2, use_gpu=True)
        self.assertLess(abs(h_cpu[0] - h_gpu[0]), 1e-5)
        for pname in m_cpu.params:
            diff_m = float(np.max(np.abs(m_cpu._m[pname] - m_gpu._m[pname])))
            self.assertLess(diff_m, 1e-5, f"Global-clipped GPU _m mismatch on {pname}: {diff_m:.3e}")

        # Verify GPU training with dropout=0.2 + warmup_steps=3 decreases loss cleanly without NaNs
        cfg_d = MemoryTreeQKVConfig(
            dim=16, num_heads=2, num_hops=2, max_segment_len=4,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=2, enable_prev_link=True, dropout=0.2,
            weight_decay=0.002, lr=0.004, grad_clip=2.0, seed=31,
        )
        m_drop = MemoryTreeQKV(vocab_size=24, config=cfg_d)
        hist = m_drop.fit_documents(docs, epochs=6, docs_per_step=3, seed=11, cosine_lr=True, warmup_steps=3, use_gpu=True)
        self.assertEqual(len(hist), 6)
        self.assertTrue(all(np.isfinite(x) for x in hist))
        self.assertLess(hist[-1], hist[0])

    def test_ff_mult_silu_numerical_gradients_and_gpu_parity(self) -> None:
        import copy
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer

        cfg = MemoryTreeQKVConfig(
            dim=8, num_heads=2, num_hops=2, max_segment_len=4,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=2, enable_prev_link=True, ff_mult=4, ff_act="silu",
            weight_decay=0.0, lr=0.002, grad_clip=100.0, seed=19,
        )
        m = MemoryTreeQKV(vocab_size=14, config=cfg)
        self.assertEqual(m.params["W1_0"].shape, (8, 32))
        self.assertEqual(m.params["W2_0"].shape, (32, 8))

        # 1. Exact numerical gradient on document path
        doc_toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4]
        doc = m._prepare_document(doc_toks)
        assert doc is not None
        _, cache = m._forward_document(doc)
        _, grads = m._backward_document(cache)
        eps = 1e-6
        for pname, idx in (("W1_0", (1, 17)), ("b1_0", (17,)), ("W2_0", (17, 2)), ("W1_1", (3, 25)), ("W2_1", (25, 0))):
            arr = m.params[pname]
            orig = float(arr[idx])
            arr[idx] = orig + eps
            _, cp = m._forward_document(doc)
            lp, _ = m._backward_document(cp)
            arr[idx] = orig - eps
            _, cm = m._forward_document(doc)
            lm, _ = m._backward_document(cm)
            arr[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(grads[pname][idx])
            self.assertLess(abs(num_g - ana_g), 1e-5, f"SiLU doc grad mismatch on {pname}: num={num_g}, ana={ana_g}")

        # 2. Exact numerical gradient on batch path
        batch = m._pack_batch([([[1, 2, 3], [4, 5, 6]], [7, 8])])
        _, bcache = m._forward_batch(batch)
        _, bgrads = m._backward_batch(np.array([9], dtype=np.int64), bcache)
        for pname, idx in (("W1_0", (0, 12)), ("W2_1", (19, 1))):
            arr = m.params[pname]
            orig = float(arr[idx])
            arr[idx] = orig + eps
            _, cp = m._forward_batch(batch)
            lp, _ = m._backward_batch(np.array([9], dtype=np.int64), cp)
            arr[idx] = orig - eps
            _, cm = m._forward_batch(batch)
            lm, _ = m._backward_batch(np.array([9], dtype=np.int64), cm)
            arr[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(bgrads[pname][idx])
            self.assertLess(abs(num_g - ana_g), 1e-5, f"SiLU batch grad mismatch on {pname}: num={num_g}, ana={ana_g}")

        # 3. Exact CPU/GPU parity for ff_mult=4, ff_act="silu"
        if get_memory_tree_gpu_trainer() is not None:
            rng = np.random.default_rng(77)
            docs = [rng.integers(1, 14, size=int(rng.integers(10, 22)), dtype=np.int64) for _ in range(4)]
            m_cpu = MemoryTreeQKV(vocab_size=14, config=cfg)
            m_gpu = copy.deepcopy(m_cpu)
            hc = m_cpu.fit_documents(docs, epochs=1, docs_per_step=4, seed=5, cosine_lr=False, use_gpu=False)
            hg = m_gpu.fit_documents(docs, epochs=1, docs_per_step=4, seed=5, cosine_lr=False, use_gpu=True)
            self.assertLess(abs(hc[0] - hg[0]), 1e-5)
            for pname in m_cpu.params:
                gdiff = float(np.max(np.abs(m_cpu._m[pname] - m_gpu._m[pname]))) * 10.0
                self.assertLess(gdiff, 1e-4, f"SiLU 4x GPU grad mismatch on {pname}: {gdiff:.3e}")

    def test_unk_deep_local_layers_doc_vs_next_step_parity_and_gpu_mask(self) -> None:
        import copy
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer

        cfg = MemoryTreeQKVConfig(
            dim=12, num_heads=2, num_hops=2, max_segment_len=5,
            boundary_ids=(11,), chunk_size=5, enable_prev_link=True,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=2, enable_pointer=False, weight_decay=0.0,
            lr=0.002, grad_clip=100.0, seed=41,
        )
        m = MemoryTreeQKV(vocab_size=14, config=cfg)
        # Document with multiple interior <UNK> (0) tokens spanning passages
        doc = [1, 2, 0, 4, 11, 5, 0, 7, 8, 11, 9, 0, 2, 3, 6]
        probs_doc, q_pos = m.predict_document_probs(doc)

        # 1. Exact parity between full-doc forward and step-by-step predict_next_probs AFTER <UNK> tokens
        for row_i, pos in enumerate(q_pos):
            p_step = m.predict_next_probs(doc[: int(pos) + 1])
            diff = float(np.max(np.abs(probs_doc[row_i] - p_step)))
            self.assertLess(diff, 1e-11, f"UNK parity mismatch at pos={pos}: max_diff={diff:.3e}")

        # 2. Strictly zero future dependence on whether next token is <UNK>
        doc_no_unk = [1, 2, 3, 4, 11, 5, 6, 7, 8, 11, 9, 10, 2, 3, 6]
        doc_mut_unk = list(doc_no_unk)
        doc_mut_unk[6] = 0
        raw_a = m.extract_document_signals(doc_no_unk)
        raw_b = m.extract_document_signals(doc_mut_unk)
        self.assertTrue(np.allclose(raw_a["probs"][:6], raw_b["probs"][:6], atol=1e-6))
        self.assertTrue(np.allclose(raw_a["s_final"][:6], raw_b["s_final"][:6], atol=1e-6))

        # 3. Exact CPU/GPU loss & gradient parity when <UNK> targets exist (plain CE + pointer CE)
        if get_memory_tree_gpu_trainer() is not None:
            docs_unk = [
                np.array(doc, dtype=np.int64),
                np.array([3, 0, 5, 6, 11, 0, 8, 9, 11, 2, 0, 4], dtype=np.int64),
            ]
            for use_ptr in (False, True):
                cfg_p = MemoryTreeQKVConfig(
                    dim=12, num_heads=2, num_hops=2, max_segment_len=5,
                    boundary_ids=(11,), chunk_size=5, enable_prev_link=True,
                    enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
                    section_size=2, enable_pointer=use_ptr, weight_decay=0.0,
                    lr=0.002, grad_clip=100.0, seed=41,
                )
                m_cpu = MemoryTreeQKV(vocab_size=14, config=cfg_p)
                m_gpu = copy.deepcopy(m_cpu)
                hc = m_cpu.fit_documents(docs_unk, epochs=1, docs_per_step=2, seed=7, cosine_lr=False, use_gpu=False)
                hg = m_gpu.fit_documents(docs_unk, epochs=1, docs_per_step=2, seed=7, cosine_lr=False, use_gpu=True)
                self.assertLess(abs(hc[0] - hg[0]), 1e-5, f"UNK GPU loss mismatch (ptr={use_ptr}): {hc[0]} vs {hg[0]}")
                for pname in m_cpu.params:
                    gdiff = float(np.max(np.abs(m_cpu._m[pname] - m_gpu._m[pname]))) * 10.0
                    self.assertLess(gdiff, 1e-4, f"UNK GPU grad mismatch (ptr={use_ptr}) on {pname}: {gdiff:.3e}")

    def test_topdown_active_plan_and_auto_stages_gradients_causality_gpu_parity(self) -> None:
        import copy
        from core.arch.memory_tree_gpu import get_memory_tree_gpu_trainer

        cfg = MemoryTreeQKVConfig(
            dim=12, num_heads=2, num_hops=2, max_segment_len=4,
            boundary_ids=(11,), chunk_size=4, enable_prev_link=True,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=3, section_prior=0.5, enable_pointer=False,
            enable_topdown_plan=True, macro_pred_weight=0.25, auto_section_threshold=0.55,
            ff_mult=2, ff_act="silu", weight_decay=0.0, lr=0.002, grad_clip=100.0, seed=53,
        )
        m = MemoryTreeQKV(vocab_size=14, config=cfg)
        doc_toks = [1, 2, 3, 11, 4, 5, 6, 11, 7, 8, 9, 11, 2, 4, 6, 11, 3, 5, 7]
        doc = m._prepare_document(doc_toks)
        assert doc is not None

        # 1. Exact numerical gradient check on ALL top-down & macro planner parameters (with macro_pred_weight=0.25!)
        # Note: macro_pred_weight uses stop-gradient on c_mat[p] target, so test all plan/macro/td weights directly
        # (and test c_mat upstream with macro_pred_weight=0.0 to avoid discrete stage-boundary threshold flips)
        cfg_grad = MemoryTreeQKVConfig(
            dim=12, num_heads=2, num_hops=2, max_segment_len=4,
            boundary_ids=(11,), chunk_size=4, enable_prev_link=True,
            enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
            section_size=3, section_prior=0.5, enable_pointer=False,
            enable_topdown_plan=True, macro_pred_weight=0.3, auto_section_threshold=0.0,
            ff_mult=2, ff_act="silu", weight_decay=0.0, lr=0.002, grad_clip=100.0, seed=53,
        )
        mg = MemoryTreeQKV(vocab_size=14, config=cfg_grad)
        _, cache = mg._forward_document(doc)
        _, grads = mg._backward_document(cache)
        eps = 1e-6
        check_params = [
            ("W_mp_x", (0, 1)), ("W_mp_h", (1, 2)), ("b_mp_u", (3,)),
            ("W_mg_x", (2, 0)), ("W_mg_h", (0, 3)), ("b_mg", (2,)),
            ("W_plan", (1, 0)), ("b_plan", (4,)), ("ln_plan_g", (2,)),
            ("W_td_s", (0, 2)), ("b_td_s", (1,)),
            ("W_td_gs", (2, 1)), ("W_td_gp", (1, 3)), ("b_td_g", (0,)),
            ("W_td_q_0", (1, 2)), ("W_td_q_1", (2, 0)),
        ]
        for pname, idx in check_params:
            arr = mg.params[pname]
            orig = float(arr[idx])
            arr[idx] = orig + eps
            _, cp = mg._forward_document(doc)
            lp, _ = mg._backward_document(cp)
            arr[idx] = orig - eps
            _, cm = mg._forward_document(doc)
            lm, _ = mg._backward_document(cm)
            arr[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(grads[pname][idx])
            self.assertLess(
                abs(num_g - ana_g), 1e-5,
                f"Top-down grad mismatch on {pname}: num={num_g:.6e}, ana={ana_g:.6e}",
            )

        # 2. Strict causality + doc-vs-next-step parity WITH autonomous surprise stages enabled
        probs_doc, q_pos = m.predict_document_probs(doc_toks)
        for row_i, pos in enumerate(q_pos):
            p_step = m.predict_next_probs(doc_toks[: int(pos) + 1])
            diff = float(np.max(np.abs(probs_doc[row_i] - p_step)))
            self.assertLess(diff, 1e-11, f"Top-down+auto_stage parity mismatch at pos={pos}: {diff:.3e}")

        # 3. Direct causal top-down steering: overriding plan_vec shifts predictions meaningfully
        p_orig = m.predict_next_probs(doc_toks)
        p_steered = m.predict_next_probs(doc_toks, plan_override=np.ones(cfg.dim) * 2.0)
        self.assertGreater(float(np.max(np.abs(p_orig - p_steered))), 1e-3)

        # 4. Exact CPU/GPU loss & gradient parity on mixed-length docs with topdown + JEPA macro loss + auto stages!
        if get_memory_tree_gpu_trainer() is not None:
            docs = [
                np.array(doc_toks, dtype=np.int64),
                np.array([5, 6, 7, 11, 8, 9, 10, 11, 2, 3, 4], dtype=np.int64),
                np.array([2, 3, 4, 11, 5, 6, 7, 11, 8, 9, 1, 11, 3, 4, 5], dtype=np.int64),
            ]
            m_cpu = MemoryTreeQKV(vocab_size=14, config=cfg)
            m_gpu = copy.deepcopy(m_cpu)
            hc = m_cpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=False, use_gpu=False)
            hg = m_gpu.fit_documents(docs, epochs=1, docs_per_step=3, seed=7, cosine_lr=False, use_gpu=True)
            self.assertLess(abs(hc[0] - hg[0]), 1e-5, f"Top-down GPU loss mismatch: cpu={hc[0]} gpu={hg[0]}")
            for pname in m_cpu.params:
                gdiff = float(np.max(np.abs(m_cpu._m[pname] - m_gpu._m[pname]))) * 10.0
                self.assertLess(gdiff, 1e-4, f"Top-down GPU grad mismatch on {pname}: {gdiff:.3e}")


if __name__ == "__main__":
    unittest.main()
