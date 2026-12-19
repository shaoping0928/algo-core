"""Quick checks are scheduling evidence only; no execution or validation credit."""
from copy import deepcopy
import unittest

from core.arch.residual_search import ResidualRuleSearch, _Fact
from probes.rule_quick_screen import audit, rank, score, summarize, windows


class QuickScreenTest(unittest.TestCase):
    def setUp(self):
        self.learner = ResidualRuleSearch()
        self.term = ("select", ("le", "x0", 0.), 1., "baseline")

    @staticmethod
    def fact(clock, active, actual, incumbent=0.):
        return (clock, 1, _Fact({"x0": -1. if active else 1.}, 0., {}, actual,
                                (actual-incumbent)**2))

    def test_past_never_overlaps_discovery_or_future(self):
        parts = windows(list(range(154)), 64, 32)
        self.assertEqual((len(parts["past"]), min(parts["past"]), max(parts["past"])), (8, 0, 31))
        self.assertEqual(parts["discovery"], list(range(32, 64)))
        self.assertEqual(parts["quick"], list(range(64, 72)))
        self.assertEqual(parts["later"], list(range(72, 128)))
        self.assertEqual(parts["remainder"], list(range(128, 154)))
        self.assertEqual(windows(list(range(100)), 63, 32)["past"], [])
        with self.assertRaises(ValueError):
            windows(list(range(100)), 31, 32)

    def test_missing_inactive_counterexample_and_veto(self):
        read = lambda *rows: score(self.learner, self.term, rows)
        self.assertEqual(read()["flag"], "unavailable")
        self.assertEqual(read(self.fact(1, False, 1.))["flag"], "inactive")
        self.assertEqual(read(self.fact(1, True, 1.))["flag"], "positive")
        self.assertEqual(read(self.fact(1, True, 0.))["flag"], "negative")
        # Better than the background but worse than the current shadow winner.
        veto = read(self.fact(1, True, .7, .7))
        self.assertGreater(veto["gain"], 0.)
        self.assertEqual(veto["flag"], "negative")
        mixed = read(self.fact(1, True, 1.), self.fact(2, True, 0.))
        self.assertEqual((mixed["flag"], mixed["wins"], mixed["losses"]), ("tie", 1, 1))
        self.assertEqual(self.learner.clock, 0)
        self.assertIsNone(self.learner.pending)
        self.assertFalse(self.learner.library.macro_rules())

    def test_delayed_evidence_does_not_change_past_band(self):
        record = dict(task="synthetic", seed=7, blocks=[dict(
            revision=1, routes=[], proposals=[
                dict(identity=[0, "a", 1], position=64, window=32, clock=64, term=self.term),
                dict(identity=[0, "b", 1], position=5, window=32, clock=5, term=self.term)],
            frames=[dict(episode=i//10, inputs=[1.], clock=i+1, baseline=[0.], error=[1.],
                         actual=[1.]) for i in range(130)])])
        old, = audit(record)
        self.assertEqual(old["later"]["flag"], "inactive")
        self.assertEqual(old["later"]["n"], 56)
        self.assertEqual(old["other_episode"]["n"], 48)
        new_record = deepcopy(record)
        new_record["blocks"][0]["frames"][128]["inputs"] = [-1.]
        new, = audit(new_record)
        self.assertEqual(new["remainder"]["first"], 129)
        self.assertEqual(summarize([new])["inactive_64_then"]["issued"]["positive"], 1)
        for method in ("discovery", "past", "quick"):
            self.assertEqual(rank(old, method), rank(new, method))
        with self.assertRaises(ValueError):
            rank(new, "later")
