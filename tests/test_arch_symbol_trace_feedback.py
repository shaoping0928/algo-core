"""A feedback decision must be computable before seeing the target."""
import unittest

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_history_span import nll
from probes.symbol_trace_feedback import AGE, RECENT, action_stats, hold, read_losses, signals


class TraceFeedbackTests(unittest.TestCase):
    def test_past_only_including_unknowns_and_node_identity(self):
        rng = np.random.default_rng(4)
        rows = rng.normal(size=(6, 192))
        rows[4] = rng.integers(0, 5, 192)
        known = rng.random(192) > .2
        actual = signals(rows, known)
        for t in range(AGE+RECENT, len(known)):
            recent = np.arange(t-RECENT, t)
            recent = recent[known[recent]]
            same = recent[rows[4, recent] == rows[4, t]]
            expected = (rows[0, same]-rows[3, same]).mean() if len(same) else 0.
            self.assertAlmostEqual(actual["node"][t], expected)
            prior = np.arange(t-1-AGE, t-1)
            expected = rows[0, t-1]-rows[0, prior[known[prior]]].mean() if known[t-1] else 0.
            self.assertAlmostEqual(actual["shock"][t], expected)
        changed = rows.copy()
        changed[:4, 92:] = 1e4
        changed[4:, 93:] = 2
        mask = known.copy()
        mask[92:] = ~mask[92:]
        for k, v in signals(changed, mask).items():
            np.testing.assert_array_equal(v[:93], actual[k][:93])
        changed = rows.copy()
        changed[:4, ~known] = 9999
        for k, v in signals(changed, known).items():
            np.testing.assert_array_equal(v, actual[k])

    def test_remote_removal_matches_independent_sequential_replay(self):
        m = build_symbol_world(list("01234567"), propagation="conditional", trace_scale=8., hidden_dim=16)
        rng = np.random.default_rng(3)
        train = rng.integers(0, 8, 513)
        m.fit_stream(train, epochs=2)
        mean = (m.circuit.R*np.bincount(train)/len(train)).astype("f")
        stream = rng.integers(0, 8, 401)
        original = m.observe(2)
        losses = read_losses(m, stream, mean)
        for t in (AGE+1, AGE+2, AGE+256, AGE+257, 400):
            i = t-AGE-1
            _, carry = m._rollout_circuit_window_cpu(stream[None, :i+1])
            node = int(losses[4, i])
            single = carry[2].copy()
            single[:, node] = mean[node]
            for j, init in enumerate((carry[2], mean[None], .5*(carry[2]+mean), single)):
                x, _ = m._rollout_circuit_window_cpu(stream[None, i+1:t], (*carry[:2], init))
                value = nll(m._batch_logits(x[:, -1]), stream[t:t+1])[0]
                self.assertAlmostEqual(float(losses[j, i]), value, places=5)
        np.testing.assert_array_equal(m._live_feature(), original)

    def test_inactive_counted_and_repeated_alarms_do_not_extend_hold(self):
        fired = np.array([[True, True, False, False, True, False]])
        np.testing.assert_array_equal(hold(fired, 3), [[True, True, True, False, True, True]])
        gain = np.array([[3., -1., 10., 10., -100., 10.]])
        result = action_stats(gain, fired, np.array([True]*4+[False, True]))
        self.assertAlmostEqual(result["conditional"], 1.)
        self.assertAlmostEqual(result["rate"], .4)
        self.assertAlmostEqual(result["delta"], .4)
        self.assertAlmostEqual(result["benefit"], .6)
        self.assertAlmostEqual(result["cost"], .2)
