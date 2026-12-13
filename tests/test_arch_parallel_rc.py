"""Causal consistency and feedback through the optional parallel RC."""
import pickle
import unittest

import numpy as np

from core.arch import build_symbol_world


def model(scale=None, gpu=False):
    return build_symbol_world([str(i) for i in range(32)], propagation="conditional",
                              hidden_dim=16, batch_size=64, seed=7, trace_scale=scale, use_gpu=gpu)


class TestParallelRC(unittest.TestCase):
    def test_same_start_and_fast_control(self):
        base, duplicate, slow = model(), model(1), model(8)
        ids = np.random.default_rng(8).integers(0, 32, size=(3, 128))
        x, dup, y = [m._rollout_circuit_batch(ids) for m in (base, duplicate, slow)]
        np.testing.assert_array_equal(dup[:, :, 160:], x[:, :, 32::4])
        np.testing.assert_array_equal(y[:, :, :160], x)
        np.testing.assert_allclose(base._batch_logits(x[0]), slow._batch_logits(y[0]), atol=1e-6)
        for invalid in (0., -1., .5, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "trace_scale"):
                model(invalid)
        # Identical steady responses, different impulse retention.
        rows = np.ones((1, 1200), dtype=np.int32)
        rows[0, 20] = 2
        y = slow._rollout_circuit_batch(rows)[0]
        self.assertGreater(y[100, 162], y[100, 40])
        self.assertAlmostEqual(y[-1, 161], y[-1, 36], places=4)

    def test_commit_fork_chunks_and_resume(self):
        m = model(8)
        ids = np.random.default_rng(80).integers(0, 32, 307)
        m.fit_stream(ids, epochs=2, window_steps=2, stream_chunks=3)
        self.assertGreater(np.linalg.norm(m.W_trace), 0)
        self.assertGreater(np.linalg.norm(m.W_gate), 0)
        full = m._rollout_circuit_batch(ids[None])[0]
        prev = m.reset_state()
        self.assertFalse(prev.any())
        for i, token in enumerate(ids):
            fork = m._step_snapshot(token, prev)
            np.testing.assert_array_equal(m._live_feature(), prev)
            prev = m.observe(token)
            np.testing.assert_allclose(prev, fork, atol=1e-6)
            np.testing.assert_allclose(prev, full[i], atol=2e-6)
            if i == 47:
                m = pickle.loads(pickle.dumps(m))
        saved = m._live_feature()
        m.generate(ids[:12], length=6)
        m.evaluate_stream(ids)
        np.testing.assert_array_equal(m._live_feature(), saved)
        a, carry = m._rollout_circuit_window_cpu(ids[None, :67])
        b, _ = m._rollout_circuit_window_cpu(ids[None, 67:], carry)
        np.testing.assert_array_equal(np.concatenate((a[0], b[0])), full)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            m.predict_probs(saved[:160])
        with self.assertRaisesRegex(ValueError, "snapshot"):
            model()._batch_logits(full)
        self.assertFalse(m.reset_state().any())

    def test_swapping_only_distant_trace_keeps_primary_and_gate(self):
        from probes.symbol_parallel_rc import interventions, nll, START
        m = model(8)
        rng = np.random.default_rng(418)
        ids, donor = rng.integers(0, 32, (2, START+16))
        m.fit_stream(donor, epochs=2)
        x = m._rollout_circuit_batch(ids[None, :-1])[0]
        other = m._rollout_circuit_batch(donor[None, :-1])[0]
        y = ids[START:]
        full = x[START-1:]
        loss = nll(m._batch_logits(full), y)
        mean = (m.circuit.R * np.bincount(donor, minlength=32) / len(donor)).astype("f")
        stats = interventions(m, ids, donor, mean, .5, loss[:, None])
        k = 64
        # Each target has its own cutoff and a donor at that cutoff. Advance
        # independent rows so later targets do not inherit the first swap.
        start = np.arange(START-1-k, len(ids)-1-k)
        init = (x[start, 32:160:4], x[start, 33:160:4], other[start, 160:])
        suffixes = ids[start[:, None] + np.arange(1, k+1)]
        replay = m._rollout_circuit_window_cpu(suffixes, init)[0][:, -1]
        np.testing.assert_array_equal(replay[:, :160], full[:, :160])
        np.testing.assert_array_equal(m._hidden(replay)[1][-1], m._hidden(full)[1][-1])
        np.testing.assert_allclose(nll(m._batch_logits(replay), y) - loss, stats["swap_64"], atol=1e-6)

    def test_readout_gradient_including_gate_to_fast_path(self):
        m = model(8)
        rng = np.random.default_rng(89)
        x = rng.normal(size=(11, m.snapshot_dim))
        fast = rng.normal(size=(11, m.hidden_dim))
        for name in ("W_trace", "W_gate", "b_gate"):
            setattr(m, name, rng.normal(0., .2, getattr(m, name).shape))
        h, tape = m._hidden(x, fast)
        dh = rng.normal(size=h.shape)
        df, grads = m._hidden_backward(tape, h, dh)
        for name, grad in dict(fast=df, **grads).items():
            p = fast if name == "fast" else getattr(m, name)
            d = rng.normal(size=p.shape)
            orig = p.copy()
            def loss(eps):
                p[:] = orig + eps * d
                return (m._hidden(x, fast)[0]*dh).sum()
            finite = (loss(1e-6)-loss(-1e-6))/2e-6
            p[:] = orig
            self.assertAlmostEqual(finite, (grad*d).sum(), places=6)

    def test_opencl_trace_training_and_readback(self):
        cpu, gpu = model(8), model(8, True)
        if gpu.gpu is None:
            self.skipTest("OpenCL unavailable")
        # Compare the same first batch, before the independent CPU Adam
        # and OpenCL AdamW updates change the primary weights.
        rng = np.random.default_rng(91)
        tokens = rng.integers(1, 32, 65)
        projection = rng.normal(0., .25, cpu.W_trace.shape)
        gate = rng.normal(0., .25, cpu.W_gate.shape)
        for m in (cpu, gpu):
            m.W_trace[:] = projection
            m.W_gate[:] = gate
            m.fit_stream(tokens, epochs=1, stream_chunks=4, window_steps=3)
            self.assertEqual(m._opt_step, 1)
            self.assertGreater(np.linalg.norm(m._adam_m["W_gate"]), 0.)
        self.assertAlmostEqual(cpu.last_loss, gpu.last_loss, places=5)
        for key in ("W_gate", "b_gate", "W_trace"):
            np.testing.assert_allclose(cpu._adam_m[key], gpu._adam_m[key], atol=1e-8)
        gpu.fit_stream(tokens, epochs=1, stream_chunks=4, window_steps=3)
        self.assertEqual(gpu._opt_step, 2)
        x = gpu._rollout_circuit_batch(tokens[None])[0]
        np.testing.assert_allclose(gpu._batch_logits(x), np.stack([gpu.predict_logits(s) for s in x]),
                                   atol=1e-5)
