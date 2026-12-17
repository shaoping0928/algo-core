from itertools import product
import pickle
import unittest

import numpy as np

from core.arch import ConditionalRuleSearch
from probes.residual_search_probe import tree_of


class ConditionalRuleTests(unittest.TestCase):
    def test_neutral_intermediates_and_independent_confirmation(self):
        rows = [(x, [.5, .5], x[0] ^ x[1] ^ x[2], None)
                for x in product(range(2), repeat=3)]
        model = ConditionalRuleSearch(window=16)
        model.propose([(x, y) for x, _, y, _ in rows] * 5, rows)
        self.assertEqual(len(model.events), 1)
        self.assertIn("pair(pair(x0,x1),x2)", model.events[0]["expression"])
        self.assertFalse(any(ev.tries for ev in model.search.library.evidence.values()))
        for x, p, y, _ in rows * 4:
            np.testing.assert_array_equal(model.predict(x, p, learn=True), p)
            self.assertFalse(model.active())
            model.settle(y)
        self.assertEqual(len(model.active()), 1)
        self.assertEqual(len(model.search.session.kernel.feedback), 32)
        before = pickle.dumps(model)
        for x, p, y, _ in rows:
            out = model.predict(x, p)
            self.assertEqual(out.argmax(), y)
            self.assertAlmostEqual(out.sum(), 1.)
        np.testing.assert_array_equal(model.predict((9, 8, 7), p), p)
        self.assertEqual(pickle.dumps(model), before)

    def test_second_block_reverses_gain(self):
        model = ConditionalRuleSearch(window=8)
        model.propose([(("u",), 0)] * 4, [(("u",), [.5, .5], 0, None)])
        for y in [0] * 8 + [1] * 8:
            model.predict(("u",), [.5, .5], learn=True)
            model.settle(y)
        self.assertFalse(model.active())
        self.assertEqual(model.events[0]["status"], "retired")
        self.assertLess(model.events[0]["blocks"][1], 0)
        self.assertFalse(model.candidates[0].table)

    def test_two_possible_outcomes_in_focused_memory(self):
        model = ConditionalRuleSearch(window=8, strengths=(1.,))
        prior = [.1, .1, .8]
        tree = tree_of([[(("a",), 0), (("a",), 1)], [(("b",), 2)]])
        model.propose([(("b",), 2)], [(("a",), prior, 0, tree)])
        for y in (0, 1) * 8:
            model.predict(("a",), prior, memory=tree, learn=True)
            model.settle(y)
        self.assertEqual(model.active(), ["focus:copy(x0)"])
        np.testing.assert_allclose(model.predict(("a",), prior, memory=tree),
                                   np.array([1.1, 1.1, .8]) / 3)
        np.testing.assert_array_equal(model.predict(("a",), prior), prior)
        np.testing.assert_array_equal(model.predict(("a",), prior, memory=tree,
                                                   exclude_focus=True), prior)

    def _same_key_readouts(self, reverse=None, trials=2):
        # The archive corrects a weak prior for u. A recent local observation
        # of the same key sometimes justifies a second, opposite correction.
        prior = [.1, .9]
        focus = tree_of([[(("u",), 1)]])
        rows = [(("u",), prior, 0, None), (("u",), prior, 1, focus)]
        model = ConditionalRuleSearch(window=16, strengths=(1.,), trials=trials)
        model.propose([(("u",), 0)], rows)
        for x, p, y, memory in rows * 16:
            model.predict(x, p, memory=memory, learn=True)
            scope = "focus" if memory else "archive"
            model.settle(1 - y if reverse == scope else y)
        return model

    def test_same_key_scopes_confirm_separately_and_reuse_on_new_memory(self):
        model = self._same_key_readouts()
        self.assertEqual(model.active(), ["archive:copy(x0)", "focus:copy(x0)"])
        archive, focus = (trial.transition.rule for trial in model.candidates)
        self.assertNotEqual(archive.rule_id, focus.rule_id)
        for scope, rule in (("archive", archive), ("focus", focus)):
            self.assertEqual(rule.metadata["scope"], scope)
            self.assertEqual(model.search.library.evidence_for(rule.rule_id).tries, 32)
            stats = model.search.session.kernel.stats(f"rule.{rule.rule_id}")
            self.assertEqual(stats.feedback_count, 32)
        before = pickle.dumps(model)
        memory = tree_of([[(("u",), 1), (("u",), 1)]])
        prior = [.1, .9]
        base = np.array([.55, .45])
        np.testing.assert_allclose(model.predict(("u",), prior, memory=memory),
                                   (base + [0., 2.]) / 3)
        np.testing.assert_allclose(model.predict(("u",), prior, memory=memory,
                                                 exclude_focus=True), base)
        np.testing.assert_allclose(model.predict(("u",), prior), base)
        self.assertEqual(pickle.dumps(model), before)

    def test_same_key_retiring_one_scope_preserves_the_other(self):
        memory = tree_of([[(("u",), 1)]])
        for rejected, survivor, expected in (("focus", "archive", [.55, .45]),
                                             ("archive", "focus", [.05, .95])):
            with self.subTest(rejected=rejected):
                model = self._same_key_readouts(reverse=rejected)
                self.assertEqual(model.active(), [f"{survivor}:copy(x0)"])
                self.assertEqual([event["status"] for event in model.events],
                                 ["active" if t.scope == survivor else "retired"
                                  for t in model.candidates])
                np.testing.assert_allclose(model.predict(("u",), [.1, .9], memory=memory),
                                           expected)
        self.assertEqual(self._same_key_readouts(trials=1).active(), ["archive:copy(x0)"])

    def test_pending_and_invalid_label(self):
        model = ConditionalRuleSearch(window=8)
        model.propose([(("a",), 0)], [(("a",), [.5, .5], 0, None)])
        with self.assertRaises(ValueError):
            model.predict(("a",), [1., 0.])
        p = model.predict(("a",), [.5, .5], learn=True)
        p[0] = 0.
        with self.assertRaises(RuntimeError):
            model.predict(("a",), [.5, .5], learn=True)
        with self.assertRaises(ValueError):
            model.settle(-1)
        model.settle(0)
        self.assertTrue(np.isfinite(model.search.session.kernel.feedback[0].gain))
        with self.assertRaises(RuntimeError):
            model.settle(1)
