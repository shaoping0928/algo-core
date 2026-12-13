"""The history interventions must agree with real suffix replay."""
import unittest

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_history_span import heads, replace_state, state, transfers


class HistorySpanTests(unittest.TestCase):
    def test_history_swap_and_reset_match_replay_without_mutating_live_state(self):
        vocab = list("01234567")
        v = len(vocab)
        m = build_symbol_world(vocab, propagation="conditional", hidden_dim=16)
        rng = np.random.default_rng(14)
        m.fit_stream(rng.integers(0, v, 300), epochs=1)
        # Put one RC pole at the integrator pole to exercise equal decay rates.
        m.circuit.R[1] = m.circuit.dt / (m.circuit.alpha_int * m.circuit.C[1])
        live = m.observe(3)
        table = transfers(m, 128)
        tokens = rng.integers(0, v, (4, 240))
        donor, _ = m._rollout_circuit_window_cpu(rng.integers(0, v, (4, 240)))
        full, _ = m._rollout_circuit_window_cpu(tokens)
        saved = full.copy()
        for k in (1, 2, 4, 16, 32, 64, 128):
            start = state(donor[:, -k-1], v)
            swap = replace_state(m, full[:, -1], state(full[:, -k-1], v), start, table[k])
            first = full[:, -k, :v]
            cold = replace_state(m, full[:, -1], state(full[:, -k], v), (first, first), table[k-1])
            for initial, result in ((start, swap), (None, cold)):
                exact, _ = m._rollout_circuit_window_cpu(tokens[:, -k:], initial)
                np.testing.assert_array_equal(result[:, :v], full[:, -1, :v])
                np.testing.assert_allclose(result, exact[:, -1], atol=3e-6)
                base, edge, _ = heads(m, result)
                np.testing.assert_allclose(base + edge, m._batch_logits(exact[:, -1]), atol=1e-5)
        np.testing.assert_array_equal(full, saved)
        np.testing.assert_array_equal(m._live_feature(), live)

    def test_recurrent_coupling_requires_different_dynamics(self):
        with self.assertRaises(ValueError):
            transfers(build_symbol_world(list("0123")), 4)
