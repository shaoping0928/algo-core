"""Verify the separation between committed passages, forecasts and outcomes."""
import unittest

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_stage_conditions import (
    AGE, START, HORIZON, anchors, extract, first_exit, passage_readings,
    predict, transition_scores, nll,
)


class StageConditionsTests(unittest.TestCase):
    def test_passage_closes_only_after_real_crossing(self):
        obs = np.array([[1.], [3.], [8.], [7.], [9.]])
        phase = np.array([1, 1, 2, 2, 2])
        x, lengths = passage_readings(obs, phase, [2, 1, 2, 0])
        np.testing.assert_array_equal(lengths, [2])
        np.testing.assert_allclose(x, [[1, 0, 0, 0], [1, 2, 0, 0],
                                      [8, 0, 2, 3.5], [8, 1, 2, 3.5]])
        self.assertEqual(first_exit(np.array([1, 1, 2, 1, 3, 3, 3, 3, 3]), np.array([0]))[0], 2)
        self.assertEqual(first_exit(np.ones(9), np.array([0]))[0], -1)

    def test_prefix_invariance_and_fixed_node_intervention(self):
        rng = np.random.default_rng(61)
        m = build_symbol_world(list("01234567"), propagation="conditional", trace_scale=8., hidden_dim=16)
        train = rng.integers(0, 8, 1024)
        m.fit_stream(train, epochs=2)
        mean = (m.circuit.R*np.bincount(train)/len(train)).astype("f")
        stream = rng.integers(0, 8, START+65)
        alternate = stream.copy()
        alternate[START+16:] = (alternate[START+16:]+1)%8
        a, b = [extract(m, s, mean) for s in (stream, alternate)]
        for feature in ("node", "phase", "fast", "tree", "context", "feedback"):
            np.testing.assert_array_equal(a[feature][:17], b[feature][:17])
        # Reconstruct the same early memory once and run both branches for
        # all eight targets. Neither node nor cutoff may drift inside a block.
        for j, i in enumerate(a["start8"]):
            pos = START+i
            _, state = m._rollout_circuit_window_cpu(stream[None, :pos-AGE])
            changed = state[2].copy()
            node = a["node"][i]
            changed[0, node] = mean[node]
            loss = []
            targets = stream[pos:pos+HORIZON]
            for trace in (state[2], changed):
                suffix = stream[None, pos-AGE:pos+HORIZON-1]
                branch = m._rollout_circuit_window_cpu(suffix, (*state[:2], trace))[0]
                loss.append(nll(m._batch_logits(branch[0, -HORIZON:]), targets))
            np.testing.assert_allclose(a["gain8"][j], np.where(targets, loss[0]-loss[1], 0.), atol=2e-6)
        self.assertEqual(len(anchors(a)["exit8"]), 8)

    def test_unseen_identity_and_nontrivial_retrieval(self):
        n = 64
        fit = {key: np.arange(n, dtype=float)[:, None] for key in ("fast", "tree", "context", "feedback")}
        fit.update(node=np.ones(n), phase=np.ones(n), known=np.ones(n, bool),
                   gain=np.repeat([-1., 1.], n//2), exit8=np.repeat([-1, 2], n//2))
        test = {k: v[[0, -1, 0]].copy() for k, v in fit.items()}
        test["node"][-1] = 3
        pred, support = predict(fit, test, dense=True)
        np.testing.assert_array_equal(support, [64, 64, 0])
        self.assertLess(pred["tree"][0, 0], 0)
        self.assertGreater(pred["tree"][1, 0], 0)
        self.assertEqual(pred["tree"][2, 0], 0)
        scores = transition_scores(fit, test, 4)
        self.assertLess(scores["fast"][0, 0], scores["identity"][0, 0])
        self.assertAlmostEqual(scores["fast"][1, 2], 0.)
        np.testing.assert_allclose(scores["identity"][:, 0], scores["identity"][:, 3])
        # With only one possible destination, the joint score is twice
        # the binary stay score, even after the factorization.
        np.testing.assert_allclose(scores["fast"][:, 3], 2*scores["fast"][:, 1])
        test["exit8"][:] = 3
        unseen = transition_scores(fit, test, 4)
        np.testing.assert_array_equal(unseen["fast"][:, 4], 0)
