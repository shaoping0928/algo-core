"""Tests for native core/arch SymbolWorldModel (multi-timescale discrete sequence world)."""
import unittest

import numpy as np

from core.arch import SymbolCircuitState, SymbolWorldModel


class SymbolWorldModelTests(unittest.TestCase):
    def test_state_isolation_and_read_only_eval(self):
        model = SymbolWorldModel(vocab_size=16, embed_dim=16, hidden_dim=24, fw_dim=8, seed=0)
        model.observe(3)
        snap = model.state.copy()
        self.assertIsInstance(snap, SymbolCircuitState)

        # evaluate_stream and generate must not mutate model.state
        metrics = model.evaluate_stream([1, 2, 3, 4, 5, 6, 7, 8] * 4, warmup=4)
        self.assertTrue(np.isfinite(metrics["nll"]))
        out = model.generate([1, 2, 3], length=10, seed=1)
        self.assertEqual(len(out), 10)
        self.assertTrue(all(1 <= t < 16 for t in out))
        self.assertEqual(model.state.step, snap.step)
        self.assertTrue(np.allclose(model.state.h_fast, snap.h_fast))
        self.assertTrue(np.allclose(model.state.h_slow, snap.h_slow))

    def test_bptt_learns_multi_step_contextual_dependency(self):
        # Grammar where token after [5, 6] depends on whether it started with 1 (-> 7) or 2 (-> 8)
        rng = np.random.default_rng(7)
        stream = []
        for _ in range(400):
            if rng.random() < 0.5:
                stream.extend([1, 5, 6, 7, 9])
            else:
                stream.extend([2, 5, 6, 8, 9])

        model = SymbolWorldModel(
            vocab_size=12,
            embed_dim=16,
            hidden_dim=32,
            fw_dim=8,
            bptt_len=20,
            batch_streams=8,
            lr=0.015,
            seed=0,
        )
        before = model.evaluate_stream(stream[:200], warmup=5)
        model.fit_stream(stream, epochs=12)
        after = model.evaluate_stream(stream[-200:], warmup=5)

        self.assertLess(after["nll"], before["nll"] * 0.5)
        self.assertGreater(after["top1"], 0.75)

        # Verify contextual disambiguation: [9, 1, 5, 6] -> 7 vs [9, 2, 5, 6] -> 8
        st1 = model.zero_state()
        for t in [9, 1, 5, 6]:
            model.observe(t, state=st1)
        st2 = model.zero_state()
        for t in [9, 2, 5, 6]:
            model.observe(t, state=st2)
        self.assertEqual(model.propose_top_k(k=1, state=st1)[0][0], 7)
        self.assertEqual(model.propose_top_k(k=1, state=st2)[0][0], 8)


if __name__ == "__main__":
    unittest.main()
