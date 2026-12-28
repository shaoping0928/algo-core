"""Research forecasts use only settled attempts, including zero-gain edits."""
import json
import unittest

import numpy as np

from core.self_growing.v4.research_forecast import ResearchForecast


class TestResearchForecast(unittest.TestCase):
    def test_issue_has_no_side_effects_and_delayed_scores_are_frozen(self):
        model = ResearchForecast()
        empty = model.export()
        first = model.issue("p", "k", (1.,), 0)
        delayed = model.issue("p", "k", (1.,), 1)
        self.assertEqual(empty, model.export())
        self.assertEqual(delayed["support"], 0)
        self.assertEqual(delayed["prediction"], 0.)
        model.settle(first, 1.)
        # A receipt issued now would predict +1, but the historical one was zero.
        self.assertEqual(model.issue("p", "k", (1.,), 1)["prediction"], 1.)
        model.settle(json.loads(json.dumps(delayed)), 1.)
        score = model.summary()["overall"]
        for metric in ("mae", "mean_mae", "kind_mae", "mse", "mean_mse", "kind_mse"):
            self.assertEqual(score[metric], 1.)
        self.assertEqual(score["n"], 2)
        self.assertEqual(score["coverage"], 0.)
        self.assertEqual(model.issue("p", "k", (1.,), 1)["support"], 1)

    def test_zeros_port_isolation_and_kind_fallback(self):
        model = ResearchForecast()
        model.settle(model.issue("a", "first", (1.,), 0), 1.)
        model.settle(model.issue("a", "first", (1.,), 1), 0.)
        model.settle(model.issue("a", "second", (1.,), 2), -1.)
        a = model.issue("a", "first", (1., 2.), 3)
        b = model.issue("a", "third", (1.,), 3)
        c = model.issue("b", "second", (1.,), 3)
        self.assertEqual((a["support"], a["kind_support"], a["neighbors"]), (3, 2, 0))
        self.assertEqual(a["prediction"], .5)
        self.assertEqual(b["kind_mean"], b["mean"])
        self.assertEqual(b["prediction"], 0.)
        self.assertEqual((c["support"], c["prediction"]), (0, 0.))
        model.settle(c, .75)
        scores = model.summary()
        self.assertEqual(scores["by_port"]["a"]["n"], 3)
        self.assertEqual(scores["by_port"]["b"]["mae"], .75)
        self.assertEqual(scores["overall"]["n"], 4)
        self.assertEqual(scores["overall"]["mae"], (3 * scores["by_port"]["a"]["mae"] + .75) / 4)

    def test_learns_opposite_effects_per_context_and_kind_without_scale_prior(self):
        model = ResearchForecast()
        scaled = ResearchForecast()
        for t in range(120):
            sign = 1. if t % 2 else -1.
            kind = "alpha" if t % 4 < 2 else "beta"
            y = sign if kind == "alpha" else -sign
            for m, scale in ((model, 1.), (scaled, 1e200)):
                receipt = m.issue("p", kind, (scale * sign, 1.), t)
                m.settle(receipt, y)
        stats = model.summary()["overall"]
        self.assertEqual(stats, scaled.summary()["overall"])
        self.assertGreater(stats["coverage"], .9)
        for name in ("mean", "kind"):
            for loss in ("mae", "mse"):
                self.assertGreater(stats[f"{loss}_gain_vs_{name}"], .5)
        self.assertGreater(model.issue("p", "alpha", (1., 1.), 120)["prediction"], .8)
        self.assertLess(model.issue("p", "beta", (1., 1.), 120)["prediction"], -.8)

    def test_fifo_window_and_detached_json_roundtrip(self):
        model = ResearchForecast(capacity=3)
        for t in range(4):
            receipt = model.issue("p", "trial", (float(t),), t)
            model.settle(receipt, float(t > 0))
            receipt["context"][0] = 100.
        self.assertEqual(model.issue("p", "trial", (), 4)["mean"], 1.)
        self.assertEqual(model.issue("p", "trial", (), 4)["support"], 3)
        data = json.loads(json.dumps(model.export(), allow_nan=False))
        self.assertEqual(data["history"]["p"][0][2], [1.])
        new = ResearchForecast()
        new.restore(data)
        self.assertEqual(new.export(), model.export())
        data["history"]["p"].clear()
        self.assertEqual(new.issue("p", "trial", (1.,), 4), model.issue("p", "trial", (1.,), 4))
        new.settle(new.issue("p", "trial", (1.,), 4), -1.)
        self.assertNotEqual(new.summary(), model.summary())
        self.assertEqual(new.summary()["overall"]["n"], 5)
        self.assertEqual(len(new.export()["history"]["p"]), 3)

    def test_invalid_inputs_cannot_corrupt_a_settled_history(self):
        with self.assertRaises(ValueError):
            ResearchForecast(0)
        model = ResearchForecast()
        r = model.issue("p", "trial", np.array([1.5]), 0)
        model.settle(r, .2)
        before = model.export()
        with self.assertRaises(ValueError):
            model.issue("p", "trial", (np.inf,), 1)
        for value in (np.nan, np.inf, -1.1):
            with self.assertRaises(ValueError):
                model.settle(model.issue("p", "trial", (), 1), value)
        self.assertEqual(model.export(), before)
