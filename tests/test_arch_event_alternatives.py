"""Historical done-rule challenges, isolated from prospective credit."""
from itertools import product
import json
import unittest

import numpy as np

from core.arch.event_alternatives import discover_alternatives, evidence
from core.arch.event_rules import _Rule, _Test, _features


class AlternativeTests(unittest.TestCase):
    def test_safe_counterexamples_narrow_a_guard_after_permuting_columns(self):
        rows = np.array([(0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0),
                         (0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 0, 0)], float)
        y = np.array([0, 1, 0, 0, 0, 1, 1, 1], bool)
        keys = [(4, 0), (4, 1), (5, 0), (5, 1), (5, 2), (5, 3), (6, 0), (7, 0)]
        for order in ((0, 1, 2), (2, 0, 1)):
            zero = np.zeros((len(y), 1))
            x = _features(np.zeros_like(rows), rows[:, order], zero, zero)
            root = _Test(order.index(0), .5, True)
            guard = _Test(order.index(1), .5, True)
            rule = _Rule(.5, root, (.33, .9), False, (guard,), (.05, .6))
            rivals = discover_alternatives(x, y, keys, rule)
            self.assertTrue(rivals)
            self.assertLessEqual(len(rivals), 5)
            self.assertEqual(discover_alternatives(x, y, keys, rule, limit=1), rivals[:1])
            narrow = rivals[0]
            self.assertEqual(len(narrow.tests), 2)
            self.assertEqual(narrow.hits, ((4, 1), (5, 3)))
            self.assertIn((4, 0), narrow.contrasts)
            for candidate in rivals:
                self.assertEqual(candidate.root, root)
                self.assertFalse(candidate.side)
                self.assertEqual(candidate.read(x[-1]), rule.read(x[-1]))
            changed = y.copy()
            changed[-2:] = False
            self.assertEqual(discover_alternatives(x, changed, keys, rule), rivals)
            report = evidence(rule, rivals, x, y, keys)
            self.assertEqual((report["n"], report["episodes"]), (6, 2))
            expected = dict(n=2, episodes=2, addresses=((4, 0), (5, 2)))
            self.assertEqual(report["current"]["triggered_safe"], expected)
            result = report["alternatives"][0]
            self.assertEqual(result["triggered_safe"]["n"], 0)
            self.assertEqual(result["disagreement"], expected)
            self.assertEqual(result["alternative_correct"], expected)
            self.assertEqual(result["current_correct"]["n"], 0)
            json.dumps(report, allow_nan=False)

    def test_keep_one_other_explanation_of_safety_until_a_real_disagreement(self):
        x = np.asarray([(0, i, i, i) for i in (0, 1, 0, 1)])
        keys = [(np.int64(i), np.int64(0)) for i in range(len(x))]
        y = 1 - x[:, 1]
        rule = _Rule(.5, _Test(0, .5, True), (.5, .7), False,
                     (_Test(1, .5, True),), (.9, .1))
        rivals = discover_alternatives(x, y, keys, rule)
        self.assertEqual(len(rivals), 1)
        self.assertNotEqual(rivals[0].tests[0].col, 1)
        self.assertEqual(rivals[0].refined, rule.refined)
        old = evidence(rule, rivals, x, y, keys)
        self.assertFalse(old["alternatives"][0]["trigger_disagreement"]["n"])
        json.dumps(old, allow_nan=False)
        new = np.asarray([(0, 1, 0, 0), (0, 0, 1, 1)])
        later = evidence(rule, rivals, new, [0, 0], [(8, 0), (8, 1)])["alternatives"][0]
        self.assertEqual(later["disagreement"]["episodes"], 1)
        self.assertEqual(later["current_correct"]["addresses"], ((8, 0),))
        self.assertEqual(later["alternative_correct"]["addresses"], ((8, 1),))

    def test_wider_components_and_a_local_correction_of_a_pair_can_coexist(self):
        x = np.array([(0, *bits) for bits in product((0, 1), repeat=3)])
        y = x[:, 1:].all(axis=1)
        keys = [(i, 0) for i in range(len(y))]
        pair = (_Test(1, .5, True), _Test(2, .5, True))
        rule = _Rule(.125, _Test(0, .5, True), (.125, .9), False, pair, (.01, .6))
        rivals = discover_alternatives(x, y, keys, rule)
        self.assertTrue(any(len(r.tests) == 1 and r.tests[0] in pair for r in rivals))
        correction = next(r for r in rivals if len(r.tests) == 3)
        self.assertEqual(correction.tests[:2], pair)
        self.assertEqual([r[1] >= .5 for r in map(correction.read, x)], y.tolist())
        self.assertIn((6, 0), correction.contrasts)
        # A different condition can still stay below the decision threshold.
        report = evidence(rule, rivals, x, y, keys)
        self.assertTrue(any(item["trigger_disagreement"]["n"] != item["disagreement"]["n"]
                            for item in report["alternatives"]))

    def test_single_column_and_unavailable_partitions(self):
        x = np.arange(7.)[:, None]
        y = np.array([1, 0, 0, 0, 0, 1, 1])
        keys = [(i, 0) for i in range(len(x))]
        rule = _Rule(.4, _Test(0, 1.5, True), (.5, .4), True)
        rivals = discover_alternatives(x, y, keys, rule)
        self.assertEqual(rivals[0].hits, ((5, 0), (6, 0)))
        self.assertEqual(discover_alternatives(x, y, keys, rule, limit=0), ())
        self.assertEqual(discover_alternatives(x, y, keys, _Rule(.4)), ())
        self.assertEqual(discover_alternatives(x, np.zeros_like(y), keys, rule), ())
        self.assertEqual(discover_alternatives(np.full_like(x, 2.), y, keys, rule), ())
        for end in (0, 1, 2, 3):
            self.assertEqual(discover_alternatives(x[:end], y[:end], keys[:end], rule), ())
        report = evidence(rule, rivals, np.empty((0, 0)), y[:0], [])
        self.assertEqual(report["n"], 0)
        self.assertEqual(report["alternatives"][0]["disagreement"]["n"], 0)
