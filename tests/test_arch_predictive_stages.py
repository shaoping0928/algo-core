"""Causal stage partitions and the fixed-stream comparison."""
import unittest

import numpy as np

from core.arch import build_symbol_world
from core.arch.predictive_stages import PredictiveStages, StageHistory
from probes.symbol_predictive_stages import (
    START, encode, group_predictions, paths, residual_table, summarize_paths, targets,
)


class PredictiveStageTests(unittest.TestCase):
    def setUp(self):
        self.x = np.tile([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], (32, 1))
        self.tree = PredictiveStages.fit(self.x, self.x[:, 1:], self.x[:, :1],
                                         parent_depth=1, child_depth=1)

    def test_far_then_near_axes(self):
        paths4 = [self.tree.route(x) for x in self.x[:4]]
        self.assertEqual(paths4, [(2, 4), (2, 5), (3, 6), (3, 7)])
        self.assertTrue(all(a == b >> 1 for a, b in paths4))

    def test_hysteresis_is_local_to_branch(self):
        self.assertEqual(self.tree.route([.01, -.01], 5), (2, 5))
        self.assertEqual(self.tree.route([1., -.01], 5), (3, 6))
        self.assertEqual(self.tree.route([1., -.01], 7), (3, 7))
        self.assertEqual(self.tree.route([.01, -.01]), (3, 6))

    def test_constant_far_still_allows_children(self):
        tree = PredictiveStages.fit(self.x, self.x[:, 1:], np.ones_like(self.x))
        a, b = tree.route(self.x[0]), tree.route(self.x[1])
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        x = np.ones_like(self.x)
        constant = PredictiveStages.fit(x, x, x)
        self.assertEqual(constant.route([1., 0.]), constant.route([-1., 5.]))

    def test_invalid_inputs(self):
        for options in (dict(parent_depth=1.5), dict(penalty=0), dict(min_count=0)):
            with self.assertRaises(ValueError):
                PredictiveStages.fit(self.x, self.x, self.x, **options)
        with self.assertRaises(ValueError):
            PredictiveStages.fit(self.x, self.x[1:], self.x)
        with self.assertRaises(ValueError):
            self.tree.route([np.nan, 1.])

    def test_summary_tracks_intervals_and_weights_frames(self):
        history = StageHistory()
        snap = history.observe((2, 4), [1.])
        history.observe((2, 4), [3.])
        history.observe((2, 5), [8.])
        history.observe((3, 7), [10.])
        history.observe((2, 4), [11.])
        np.testing.assert_array_equal(snap, [[1.], [1.]])
        self.assertEqual([(s.first, s.stop) for s in history.leaves],
                         [(0, 2), (2, 3), (3, 4), (4, 5)])
        self.assertEqual([(s.first, s.stop, s.identity) for s in history.parents],
                         [(0, 2, 2), (2, 3, 3), (3, 4, 2)])
        self.assertEqual(history.parents[0].mean, [4.])
        np.testing.assert_allclose(history.parents[0].motion, [7/3])
        self.assertEqual(history.parents[0].end, "cut")
        self.assertIsNone(history.parents[-1].end)

    def test_causal_prefix_and_target_alignment(self):
        rng = np.random.default_rng(13)
        m = build_symbol_world(list("01234567"), propagation="conditional", trace_scale=8., hidden_dim=16)
        train = rng.integers(0, 8, 1024)
        m.fit_stream(train, epochs=2)
        mean = (m.circuit.R*np.bincount(train)/len(train)).astype("f")
        stream = rng.integers(0, 8, START+64)
        other = stream.copy()
        other[START:] = (other[START:]+1)%8
        a, b = [encode(m, s, mean) for s in (stream, other)]
        fit = encode(m, train, mean)
        idx, y = targets(train, m.W1[:8])
        tree = PredictiveStages.fit(fit["joint"][idx], y["near"], y["far"], min_count=2)
        pa, pb = [paths(r, "joint", tree) for r in (a, b)]
        np.testing.assert_array_equal(pa[:START], pb[:START])
        np.testing.assert_allclose(summarize_paths(pa, a["fast"])[:START],
                                   summarize_paths(pb, b["fast"])[:START])
        idx, y = targets(stream, np.arange(8)[:, None])
        self.assertEqual(idx[0], START-1)
        self.assertEqual(idx[-1]+32, len(stream)-1)
        self.assertEqual(y["near"][0, 0], stream[START:START+8].mean())
        self.assertEqual(y["far"][0, 0], stream[START+8:START+32].mean())

    def test_unseen_group_and_unknown_targets(self):
        marginal = np.array([0., .2, .8])
        y = np.array([[2.], [3.]])
        pred, freq = group_predictions([1, 2], [3], y, np.array([[0, 1], [2, 2]]), marginal)
        np.testing.assert_allclose(pred, [[2.5]])
        np.testing.assert_allclose(freq[0], marginal)
        actual, expected = residual_table(np.array([2, 1, 2]), np.array([1, 0, 2]),
                                          np.tile(marginal, (3, 1)), 3)
        np.testing.assert_array_equal(actual, [[0., 0., 0.], [0., 0., 0.], [0., 1., 1.]])
        np.testing.assert_allclose(expected, [[0., 0., 0.], [0., 0., 0.], [0., .4, 1.6]])
