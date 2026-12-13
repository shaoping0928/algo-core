"""Tests for SymbolWorldModel integrated onto NodeBank, NodeCircuitField, EdgeBank, and ExperienceTree."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SymbolEncoder, SymbolWorldModel, build_symbol_world


class SymbolWorldModelTests(unittest.TestCase):
    def test_relative_rc_scale_and_frequency_order(self):
        tokens = np.array([0, 1, 1, 1, 1, 2, 2, 3])
        models = [build_symbol_world(list("0123"), rc_mode=m)
                  for m in ("relative", "uniform", "legacy", "entropy")]
        for m in models:
            m._adapt_node_time_constants(tokens)
        relative, uniform, old, entropy = models
        for key in ("C", "R"):
            a = getattr(relative.circuit, key)
            self.assertLess(a[1], a[2])
            self.assertLess(a[2], a[3])
            self.assertEqual(a[3], a[0])
            np.testing.assert_allclose(getattr(uniform.circuit, key), a[tokens].mean())
            b = getattr(entropy.circuit, key)
            self.assertLess(b[1], b[2])
            self.assertLess(b[2], b[3])
            self.assertAlmostEqual(b[tokens].mean(), (getattr(entropy.circuit, key.lower()+"_min")
                                                     + getattr(entropy.circuit, key.lower()+"_max")) / 2)
        for m in models:
            before = np.stack((m.circuit.R, m.circuit.C))
            m._adapt_node_time_constants(np.tile(tokens, 16))
            after = np.stack((m.circuit.R, m.circuit.C))
            if m is old:
                self.assertTrue((after < before).all())
            else:
                np.testing.assert_allclose(after, before, atol=1e-14, rtol=0)

    def test_relative_rc_resume_counts_real_inputs_once_across_epochs(self):
        tokens = np.array([1, 1, 1, 2, 0] * 7 + [2, 3, 3, 3] * 6)
        for mode in ("relative", "uniform", "entropy"):
            m = build_symbol_world(list("0123"), rc_mode=mode)
            m.fit_stream(tokens[:35], epochs=3, stream_chunks=4)
            m = pickle.loads(pickle.dumps(m))
            m.fit_stream(tokens[35:], epochs=1, stream_chunks=2)
            m.reset_state()
            m.observe(3)
            m.evaluate_stream(tokens, warmup=2)
            np.testing.assert_array_equal(m._rc_counts, np.bincount(tokens))
            ref = build_symbol_world(list("0123"), rc_mode=mode)
            ref.fit_stream(tokens, epochs=1)
            np.testing.assert_array_equal(m.circuit.C, ref.circuit.C)
            np.testing.assert_array_equal(m.circuit.R, ref.circuit.R)

    def test_entropy_rc_handles_constant_and_rare_inputs(self):
        m = build_symbol_world(list("0123"), rc_mode="entropy")
        fresh = m.circuit.R[3]
        m.fit_stream([1] * 100, epochs=1)
        self.assertEqual(m.circuit.R[1], m.circuit.r_min)
        m.fit_stream([1, 2], epochs=1)
        self.assertEqual(m.circuit.R[2], m.circuit.r_max)
        self.assertEqual(m.circuit.R[3], fresh)
        self.assertTrue(np.isfinite(m.predict_probs()).all())

    def test_rc_legacy_checkpoint_and_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "rc_mode"):
            build_symbol_world(list("0123"), rc_mode="invalid")
        old = build_symbol_world(list("0123"))
        del old.rc_mode, old._rc_counts
        restored = pickle.loads(pickle.dumps(old))
        restored.fit_stream([1, 2, 3, 3], epochs=1)
        self.assertEqual(restored.rc_mode, "legacy")
        self.assertIsNone(restored._rc_counts)
        self.assertAlmostEqual(restored.circuit.C[1], restored.circuit.c_max)

    def test_signed_edges_update_from_real_prediction_errors_only(self):
        m = build_symbol_world(list("01234"), propagation="edge", max_edges_per_node=2)
        m._refresh_edges_from_stream(np.array([1, 2, 1, 3, 1, 2]))
        snap = m.observe(1)
        head = m.edge_readout
        pred = m.predict_logits(snap)
        self.assertFalse(head.weights.any())
        tape = head.forward(snap[None], None, pred[None])
        err = m.predict_probs(snap)[None]
        err[0, 3] -= 1.
        head.update(tape, np.zeros((1, 1)), err, None)
        after = m.predict_logits(snap)
        self.assertLess(after[2], pred[2])
        self.assertGreater(after[3], pred[3])
        self.assertEqual(after[4], pred[4])
        self.assertFalse(head.weights[0].any())
        m._refresh_edges_from_stream(np.array([1, 3, 1, 3, 1, 3]))
        np.testing.assert_array_equal(after, m.predict_logits(snap))
        m._refresh_edges_from_stream(np.array([1, 4] * 10))
        self.assertEqual(m.predict_logits(snap)[4], pred[4])

    def test_conditional_edge_gradient_includes_all_outgoing_messages(self):
        m = build_symbol_world(list("01234"), propagation="conditional", hidden_dim=16)
        m._refresh_edges_from_stream(np.array([1, 2, 1, 3, 1, 2]))
        x = np.stack([m.observe(1), m.observe(1), m.observe(0)])
        head = m.edge_readout
        rng = np.random.default_rng(4)
        head.weights[1:] = rng.normal(size=head.weights[1:].shape)
        h = rng.normal(size=(3, 16)).astype(np.float32)
        d = rng.normal(size=(3, 5)).astype(np.float32)
        direction = rng.normal(size=h.shape).astype(np.float32)
        def loss(hidden):
            logits = np.zeros_like(d)
            head.forward(x, hidden, logits)
            return float((d * logits).sum())
        finite = (loss(h + 0.001 * direction) - loss(h - 0.001 * direction)) / 0.002
        grad = np.zeros_like(h)
        tape = head.forward(x, h, np.zeros_like(d))
        head.update(tape, h, d, grad)
        self.assertAlmostEqual(float((grad * direction).sum()), finite, delta=0.001)
        self.assertFalse(grad[-1].any())

    def test_edge_modes_use_identical_live_fork_batch_and_restored_states(self):
        stream = [1, 4, 2, 3, 4, 1, 2, 4, 3, 2] * 9
        for mode, gpu in (("off", False), ("edge", False), ("conditional", False),
                          ("conditional", True)):
            with self.subTest(mode=mode, gpu=gpu):
                m = build_symbol_world(list("01234"), propagation=mode, use_gpu=gpu,
                                       batch_size=16, hidden_dim=32)
                m.fit_stream(stream, stream_chunks=4, epochs=2, window_steps=3)
                if m.edge_readout:
                    self.assertTrue(m.edge_readout.weights.any())
                    saved = m.edge_readout.weights.copy()
                snap = m.reset_state()
                history = []
                for t in stream[:35]:
                    snap = m._step_snapshot(t, snap)
                    np.testing.assert_allclose(snap, m.observe(t), atol=1e-6)
                    history.append(snap)
                logits = m._batch_logits(np.stack(history))
                np.testing.assert_allclose(logits, [m.predict_logits(s) for s in history], atol=1e-5)
                m.evaluate_stream(stream)
                m.generate(stream[:5], length=5)
                restored = pickle.loads(pickle.dumps(m))
                np.testing.assert_allclose(m.predict_probs(), restored.predict_probs())
                if m.edge_readout:
                    np.testing.assert_array_equal(saved, m.edge_readout.weights)

    def test_one_node_per_char_isolation_and_experience_tree(self):
        charset = ["<UNK>"] + [chr(ord("a") + i) for i in range(12)]
        world = build_symbol_world(charset, hidden_dim=32, experience_tree=True, seed=0)
        self.assertIsInstance(world.encoder, SymbolEncoder)
        self.assertIsInstance(world, SymbolWorldModel)
        self.assertEqual(len(world.node_bank.nodes), len(charset))
        self.assertEqual(world.circuit.n_nodes, len(charset))

        # Encode produces a valid State over the character NodeBank
        st = world.encoder.encode(np.array([2.0]))
        self.assertEqual(st.dim, len(charset))
        self.assertEqual(float(st.as_array()[2]), 1.0)

        # Observe advances live NodeCircuitField and logs real transitions to ExperienceTree
        world.observe("a", record_experience=True)
        snap = world.observe("b", record_experience=True)
        self.assertEqual(len(world.experience_tree.frames), 1)
        self.assertTrue(np.allclose(snap[len(charset):], world.circuit.snapshot()))

        # evaluate_stream and generate must be strictly read-only on live NodeCircuitField
        metrics = world.evaluate_stream([1, 2, 3, 4, 5, 6] * 6, warmup=4)
        self.assertTrue(np.isfinite(metrics["nll"]))
        out = world.generate([1, 2, 3], length=8, seed=1)
        self.assertEqual(len(out), 8)
        self.assertTrue(all(1 <= t < len(charset) for t in out))
        self.assertTrue(np.allclose(snap[len(charset):], world.circuit.snapshot()))

    def test_snapshots_match_live_and_forked_predictions_after_reset(self):
        world = build_symbol_world(["<UNK>", "a", "b", "c"])
        world.fit_stream([1, 2, 3] * 25, epochs=1)
        branch = world.reset_state()
        self.assertEqual(branch.shape, (20,))
        np.testing.assert_array_equal(world.predict_probs(branch), world.predict_probs())
        for token in (2, 0, 1, 3):
            branch = world._step_snapshot(token, branch)
            committed = world.observe(token)
            np.testing.assert_allclose(committed, branch, atol=1e-6)
            np.testing.assert_array_equal(world.predict_probs(committed), world.predict_probs())
        saved = world.predict_probs(committed)
        world.observe(2)
        world.reset_state()
        np.testing.assert_array_equal(world.predict_probs(committed), saved)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            world.predict_logits(world.circuit.snapshot())

    def _check_window_training(self, use_gpu):
        for window, tokens in (
            (1, [1, 2, 3, 4] * 64 + [1]),
            (3, [1, 2, 0, 4] * 21 + [1, 2, 3, 4]),
            (0, [1, 2, 3, 4] * 17),
            (1, [1, 2]),
        ):
            with self.subTest(window=window, length=len(tokens)):
                world = build_symbol_world(["<UNK>", "a", "b", "c", "d"],
                                           hidden_dim=32, batch_size=32, use_gpu=use_gpu)
                if use_gpu and world.gpu is None:
                    self.skipTest("OpenCL unavailable")
                before = world.W1.copy()
                world.fit_stream(tokens, epochs=2, stream_chunks=4, window_steps=window)
                valid = np.count_nonzero(tokens[1:])
                self.assertEqual(world.total_tokens_trained, 2 * valid)
                self.assertEqual(world._opt_step, 2 * ((valid + 31) // 32))
                self.assertTrue(np.isfinite(world.last_loss))
                self.assertFalse(np.array_equal(before, world.W1))

    def test_cpu_window_training(self):
        self._check_window_training(False)

    def test_opencl_window_training(self):
        self._check_window_training(True)

    def test_opencl_conditional_first_loss_and_edge_gradients_match_cpu(self):
        tokens = np.random.default_rng(314).integers(1, 32, size=128)
        models = [build_symbol_world([str(i) for i in range(32)], hidden_dim=32,
                                     batch_size=256, propagation="conditional", use_gpu=use_gpu)
                  for use_gpu in (False, True)]
        cpu, device = models
        if device.gpu is None:
            self.skipTest("OpenCL unavailable")
        for world in models:
            world.fit_stream(tokens, epochs=1, stream_chunks=4, window_steps=3)
        self.assertAlmostEqual(cpu.last_loss, device.last_loss, places=5)
        np.testing.assert_allclose(cpu.edge_readout.weights, device.edge_readout.weights, atol=1e-6)

    def test_stream_preserves_each_real_pair_even_with_empty_final_window(self):
        tokens = np.arange(1, 39, dtype=np.int32)
        tokens[::5] = 0
        world = build_symbol_world([str(i) for i in range(39)], batch_size=7)
        pairs = []

        def record(x, y, step, total):
            pairs.extend(zip(x[:, :39].argmax(axis=1), y))
            return 0.

        with patch.object(world, "_cpu_train_step", side_effect=record):
            world.fit_stream(tokens, epochs=1, stream_chunks=4, window_steps=1)
        self.assertCountEqual(pairs, [(x, y) for x, y in zip(tokens, tokens[1:]) if y])

    def test_node_circuit_learns_contextual_dependency_and_edges(self):
        # Grammar where token after [5, 6] depends on whether it started with 1 (-> 7) or 2 (-> 8)
        charset = ["<UNK>"] + [f"t{i}" for i in range(1, 12)]
        rng = np.random.default_rng(7)
        stream = []
        for _ in range(400):
            if rng.random() < 0.5:
                stream.extend([1, 5, 6, 7, 9])
            else:
                stream.extend([2, 5, 6, 8, 9])

        world = build_symbol_world(charset, hidden_dim=48, batch_size=32, lr=0.015, seed=0)
        before = world.evaluate_stream(stream[:200], warmup=5)
        world.fit_stream(stream, epochs=10, stream_chunks=8)
        after = world.evaluate_stream(stream[-200:], warmup=5)

        # EdgeBank populated with real symbol transitions
        self.assertGreater(len(world.edge_bank.edges), 0)
        # Rare tokens (7, 8) get slower capacitance C than frequent token (9)
        self.assertGreater(world.circuit.C[7], world.circuit.C[9])

        self.assertLess(after["nll"], before["nll"] * 0.4)
        self.assertGreater(after["top1"], 0.75)

        # Verify NodeCircuitField potentials disambiguate [9, 1, 5, 6] -> 7 vs [9, 2, 5, 6] -> 8
        snap1 = None
        for t in [9, 1, 5, 6]:
            snap1 = world._step_snapshot(t, snap1)
        snap2 = None
        for t in [9, 2, 5, 6]:
            snap2 = world._step_snapshot(t, snap2)
        self.assertEqual(world.propose_top_k(k=1, snapshot=snap1)[0][0], 7)
        self.assertEqual(world.propose_top_k(k=1, snapshot=snap2)[0][0], 8)

    def test_sparse_csr_matches_dense_circuit_and_gpu_streaming(self):
        charset = ["<UNK>"] + [f"c{i}" for i in range(1, 32)]
        rng = np.random.default_rng(11)
        stream = []
        for _ in range(300):
            if rng.random() < 0.5:
                stream.extend([1, 4, 5, 6, 10])
            else:
                stream.extend([2, 4, 5, 7, 10])

        world = build_symbol_world(
            charset, hidden_dim=32, batch_size=32, lr=0.015, use_gpu=True, seed=0,
        )
        world._refresh_edges_from_stream(np.asarray(stream, dtype=np.int32))
        world._adapt_node_time_constants(np.asarray(stream, dtype=np.int32))

        # Sparse CSR rollout must match dense NodeCircuitField.advance_batch
        sample = np.asarray(stream[:20], dtype=np.int32).reshape(2, 10)
        fast_out, _ = world._rollout_circuit_window_cpu(sample, state=None)
        dense_coupling = world._get_coupling()
        prev = None
        for t in range(10):
            oh = np.zeros((2, len(charset)), dtype=float)
            oh[np.arange(2), sample[:, t]] = 1.0
            snap = world.circuit.advance_batch(
                oh, world.node_bank.nodes, prev, coupling=dense_coupling,
            )
            self.assertTrue(np.allclose(fast_out[:, t, : len(charset)], oh, atol=1e-5))
            self.assertTrue(np.allclose(fast_out[:, t, len(charset) :], snap, atol=1e-5))
            prev = snap

        before = world.evaluate_stream(stream[:150], warmup=5)
        world.fit_stream(stream, epochs=8, stream_chunks=8, window_steps=16)
        after = world.evaluate_stream(stream[-150:], warmup=5)
        self.assertLess(after["nll"], before["nll"] * 0.45)
        self.assertGreater(after["top1"], 0.70)

        # Pickle safety even when GPU backend is active
        restored = pickle.loads(pickle.dumps(world))
        res_after = restored.evaluate_stream(stream[-150:], warmup=5)
        self.assertAlmostEqual(after["nll"], res_after["nll"], places=4)


if __name__ == "__main__":
    unittest.main()
