from math import log2
import pickle
import unittest

from core.arch import PointerPath, PointerSearchConfig
from tests.test_pointer_search import controller, load, teach


class PointerCreditTests(unittest.TestCase):
    def test_aliases_delay_but_do_not_discard_the_rule(self):
        model = controller(min_evidence_bits=2)
        path = PointerPath(-1, (1,))
        for i in range(6):
            load(model, (1, 2), (3, 2), (4, 2), (5, 6), (7, 8))
            self.assertIsNone(model.predict([1]))
            teach(model, [1], 2)
            stat = model.rules.evidence[path]
            self.assertEqual(stat.hits, i)
            self.assertAlmostEqual(stat.bits, i * log2(4 / 3))
            self.assertEqual(model.rules.verified(path), i == 5)
        saved = pickle.dumps(model.rules)
        self.assertEqual(model.predict([1]), 2)
        self.assertEqual(pickle.dumps(model.rules), saved)
        teach(model, [1], 6)
        self.assertAlmostEqual(stat.bits, 5 * log2(4 / 3) - 1)
        self.assertFalse(model.rules.verified(path))

    def test_shared_result_has_no_selection_information(self):
        model = controller(min_evidence_bits=2)
        for _ in range(7):
            load(model, (1, 2), (3, 2))
            teach(model, [1], 2)
        path = PointerPath(-1, (1,))
        self.assertEqual(model.rules.evidence[path].bits, 0.0)
        self.assertEqual(model.rules.evidence[path].hits, 6)
        self.assertFalse(model.rules.verified(path))
        for _ in range(2):
            load(model, (1, 2), (3, 4), (5, 6))
            teach(model, [1], 2)
        self.assertTrue(model.rules.verified(path))

    def test_negative_offset_pool_uses_only_forecast_records(self):
        model = controller(min_evidence_bits=2)
        path = PointerPath(-1, (1, -1))
        for i in range(3):
            load(model, (1, 2), (3, 2), (4, 5), (6, 7), (1, 8), (None, 9), (10, None))
            model.forecast([1], learn=True)
            snapshot = model.rules.pending[0]
            if i:
                self.assertEqual(snapshot.terminal_counts[path], (1, 3))
            model.focus(model.remember_leaf((3, 11)))
            model.observe_result([1], 3)
        self.assertEqual(model.rules.evidence[path].bits, 2)
        self.assertTrue(model.rules.verified(path))

    def test_baseline_and_net_hit_checks_still_apply(self):
        model = controller(min_evidence_bits=1)
        path = PointerPath(-1, (1,))
        load(model, (1, 2), (3, 4), (5, 6))
        teach(model, [1], 2)
        teach(model, [1], 2, baseline=2)
        self.assertFalse(model.rules.verified(path))
        teach(model, [1], 2, baseline=2)
        self.assertFalse(model.rules.verified(path))
        teach(model, [1], 2)
        self.assertTrue(model.rules.verified(path))

    def test_relay_and_disjoint_labels(self):
        from probes.pointer_credit_probe import samples, run_arm
        for name, first in (("unique", 3), ("mixed", 4), ("far", 6)):
            report = run_arm(*samples(801, name), "bits", True)
            self.assertEqual(report["reports"]["6"]["first"], first)
            self.assertEqual(report["reports"]["6"]["frozen"]["correct"], 32)
            self.assertEqual(report["trace"][1]["trials"][0]["counts"],
                             (3 if name == "far" else 1, 5))

    def test_invalid_thresholds(self):
        for threshold in (True, "2", -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                PointerSearchConfig(min_evidence_bits=threshold)
