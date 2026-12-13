"""Tests for SymbolWorldModel integrated onto NodeBank, NodeCircuitField, EdgeBank, and ExperienceTree."""
import pickle
import unittest

import numpy as np

from core.arch import SymbolEncoder, SymbolWorldModel, build_symbol_world


class SymbolWorldModelTests(unittest.TestCase):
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
        self.assertTrue(np.allclose(snap, world.circuit.snapshot()))

        # evaluate_stream and generate must be strictly read-only on live NodeCircuitField
        metrics = world.evaluate_stream([1, 2, 3, 4, 5, 6] * 6, warmup=4)
        self.assertTrue(np.isfinite(metrics["nll"]))
        out = world.generate([1, 2, 3], length=8, seed=1)
        self.assertEqual(len(out), 8)
        self.assertTrue(all(1 <= t < len(charset) for t in out))
        self.assertTrue(np.allclose(snap, world.circuit.snapshot()))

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
