from copy import deepcopy
from dataclasses import replace
import pickle
import unittest

from core.arch import PointerSearchConfig
from core.arch.feature_relay import _lookup_keys
from probes.relay_recall_probe import configure, mount, prepare, step


class RelayRecallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stable = prepare(1201)
        cls.tentative = prepare(1205)

    def test_forecast_freezes_eligibility_without_choosing_operators(self):
        model, streams = deepcopy(self.stable)
        configure(model, "both")
        rules = model.rules
        case = streams["shift"][0]
        mount(model, case.rows, case.order)
        before = pickle.dumps(rules)
        self.assertIsNone(model.forecast([case.query]).value)
        self.assertIsNone(model.forecast([case.query], learn=True).value)
        index = rules.pending[0].relays
        self.assertTrue(set(index.archive) - set(index.internal_roots))
        self.assertFalse(index.private_seeds)
        self.assertFalse(index.recall_trace)
        with self.assertRaises(ValueError):
            model.observe_result([-1], case.answer)
        model.begin_episode()
        self.assertEqual(before, pickle.dumps(rules))

    def test_recall_and_retention_are_separate(self):
        initial, streams = self.stable
        case = streams["shift"][0]
        for mode, keep in (("recall", False), ("both", True)):
            model = deepcopy(initial)
            configure(model, mode)
            row, detail = step(model, case, True)
            self.assertEqual(row["slots"], 3)
            self.assertLessEqual(row["terms"], 400)
            self.assertTrue(row["recalled"])
            self.assertNotEqual(detail["fallback"], detail["selected"])
            self.assertTrue(row["produced"])
            self.assertEqual(bool(row["admitted"]), keep)
            self.assertEqual(bool(row["used"]), keep)
            self.assertLessEqual(len(model.rules.evidence), 32)
            self.assertEqual(set(model.rules.concepts.roots), set(initial.rules.concepts.roots))

    def test_exploration_reuses_one_slot_without_conferring_a_vote(self):
        model, streams = deepcopy(self.tentative)
        configure(model, "explore")
        rules = model.rules
        case = streams["shift"][0]
        mount(model, case.rows, case.order)
        model.forecast([case.query], learn=True)
        index = rules.pending[0].relays
        for key in index.reserve:
            stat = rules.structure.candidates[key]
            self.assertFalse(stat.promoted)
            self.assertGreater(2 * stat.support, rules.structure.minimum)
        added = model.observe_result([case.query], case.answer).proposed
        self.assertIn(index.probe_seed, index.reserve)
        self.assertEqual(set(index.private_seeds) & set(index.reserve), {index.probe_seed})
        self.assertLessEqual(len(index.private_seeds), 3)
        self.assertNotIn(index.probe_seed, rules.concepts.roots)
        self.assertTrue(any(index.probe_seed in rules.evidence[p].borrowed for p in added))
        for p in added:
            self.assertNotEqual(p.link.root, index.probe_seed)
            self.assertFalse(rules.verified(p))
            self.assertEqual(rules.evidence[p].hits, 0)
        for case in streams["shift"][1:3]:
            self.assertFalse(step(model, case)[0]["online"])
        self.assertTrue(step(model, streams["shift"][3])[0]["online"])

    def test_ineligible_candidates_cannot_be_borrowed(self):
        model, streams = deepcopy(self.tentative)
        configure(model, "explore")
        for stat in model.rules.structure.candidates.values():
            if not stat.promoted:
                stat.hits = stat.opportunities = 2
        row, _ = step(model, streams["shift"][0])
        self.assertEqual(row["probes"], 0)

    def test_key_direction_and_zero_products(self):
        for x, y, a, b, kind in ((9, 5, 7, 11, "difference"),
                                  (9, 5, 11, 7, "difference"),
                                  (2, 6, 3, 1, "ratio"),
                                  (0, 2, 5, 0, "ratio"),
                                  (3, 0, 0, 7, "ratio")):
            shared = set(_lookup_keys(x, y)) & set(_lookup_keys(b, a))
            self.assertIn(kind, {k for k, _ in shared})
        self.assertFalse(_lookup_keys(1., 1.))
        self.assertFalse(_lookup_keys(float("inf"), 0.))
        for kwargs in (dict(evidence_retention=True), dict(evidence_retention=1),
                       dict(structure_search="explore")):
            with self.assertRaises(ValueError):
                replace(PointerSearchConfig(), **kwargs)
