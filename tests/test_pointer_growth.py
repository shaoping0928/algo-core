"""Factual validation, specialization and bounded evidence retention."""
import pickle
import unittest
from unittest.mock import patch

from core.arch import PointerPath, PointerSearchConfig, ReferenceRuleController
from tests.test_pointer_search import load, teach


def learner(capacity=8, **settings):
    return ReferenceRuleController(
        path_search=PointerSearchConfig(max_hops=1, **settings), max_rules=capacity,
    )


class PointerGrowthTests(unittest.TestCase):
    def test_compound_guard_resolves_ambiguity_no_single_test_can_remove(self):
        def episode(ctrl, start):
            a, b, c, out, u, v, w, x = range(start, start + 8)
            # Every pair of input fields also occurs in a competing record.
            load(ctrl, (a, b, c, out), (a, b, u, x), (a, v, c, x), (w, b, c, x))
            return (a, b, c), out

        old = learner()
        new = learner(max_guards_per_hop=2)
        for ctrl in (old, new):
            for i in range(3):
                query, target = episode(ctrl, 10 * i)
                self.assertIsNone(ctrl.predict(query))
                teach(ctrl, query, target)
        self.assertIsNone(old.predict(episode(old, 30)[0]))
        query, target = episode(new, 30)
        result = new.forecast(query)
        self.assertEqual(result.value, target)
        self.assertEqual(len(result.path.guards), 2)
        self.assertEqual(new.rules.evidence[result.path].hits, 2)
        load(new, (*query, target), (*query, 99))
        self.assertIsNone(new.predict(query))

    def test_specialization_keeps_general_and_nested_trials_separate(self):
        ctrl = learner(32, max_guards_per_hop=3, max_specializations=3)
        load(ctrl, (1, 2, 3, 4, 5))
        paths = teach(ctrl, (1, 2, 3, 4), 5)
        variants = [p for p in paths if p.query_offset == -4]
        self.assertEqual([len(p.guards) for p in variants], [0, 1, 2, 3])
        self.assertTrue(all(set(a.guards) < set(b.guards) for a, b in zip(variants, variants[1:])))
        load(ctrl, (1, 2, 3, 4, 5))
        teach(ctrl, (1, 7, 3, 4), 5)
        self.assertEqual([ctrl.rules.evidence[p].hits for p in variants], [1, 1, 1, 0])
        limited = learner(32, max_guards_per_hop=3, max_specializations=1)
        load(limited, (1, 2, 3, 4, 5))
        self.assertLessEqual(max(len(p.guards) for p in teach(limited, (1, 2, 3, 4), 5)), 1)

    def test_order_of_discovery_does_not_fragment_the_same_conjunction(self):
        ctrl = learner(32, max_guards_per_hop=2)
        # Different numbers of competitors reverse the greedy elimination order.
        path = PointerPath(-3, (3,), ((0, -2, 1), (0, -1, 2)))
        for i, extra in enumerate(((1, 8, 3, 0), (1, 2, 8, 0))):
            load(ctrl, (1, 2, 3, 4), (1, 2, 9, 0), (1, 9, 3, 0), extra)
            teach(ctrl, (1, 2, 3), 4)
            self.assertEqual(ctrl.rules.evidence[path].hits, i)

    def test_rediscovered_rule_above_all_thresholds_still_has_to_predict_again(self):
        ctrl = learner(2, evidence_capacity=2, min_confirmations=1)
        load(ctrl, (1, 2))
        for _ in range(3):
            teach(ctrl, (1,), 2)
        for _ in range(4):
            teach(ctrl, (2,), 1)
        rules = ctrl.rules
        a = PointerPath(-1, (1,))
        rules.max_rules = 1
        teach(ctrl, (2,), 1)
        self.assertEqual(rules.evidence_archive[a].hits, 2)
        rules.max_rules = 2
        teach(ctrl, (1,), 2)
        self.assertEqual(rules.evidence[a].hits, 2)
        self.assertIsNone(ctrl.predict((1,)))
        teach(ctrl, (1,), 2)
        self.assertEqual(ctrl.predict((1,)), 2)

    def test_failed_precision_cannot_monopolize_positive_bit_slot(self):
        ctrl = learner(1, min_precision=0.8, evidence_retention=True, min_evidence_bits=2)
        load(ctrl, *((i, i+1, i+2) for i in range(0, 30, 3)))
        for _ in range(3):
            teach(ctrl, (0,), 2)
        self.assertEqual(ctrl.predict((0,)), 2)
        teach(ctrl, (0,), 1)
        self.assertEqual(list(ctrl.rules.evidence), [PointerPath(-1, (1,))])
        for _ in range(3):
            teach(ctrl, (0,), 1)
        self.assertEqual(ctrl.predict((0,)), 1)

    def test_archived_negative_history_is_preserved_and_recoverable(self):
        ctrl = learner(1, min_precision=0.75, evidence_capacity=1)
        load(ctrl, (1, 2, 3))
        a, b = PointerPath(-1, (1,)), PointerPath(-1, (2,))
        rules = ctrl.rules
        teach(ctrl, (1,), 2)
        teach(ctrl, (1,), 3)
        self.assertEqual(rules.evidence_archive[a].misses, 1)
        self.assertEqual(list(rules.evidence), [b])
        teach(ctrl, (1,), 2)
        self.assertEqual(list(rules.evidence_archive), [b])
        self.assertEqual((rules.evidence[a].hits, rules.evidence[a].misses), (0, 1))
        for _ in range(3):
            self.assertIsNone(ctrl.predict((1,)))
            teach(ctrl, (1,), 2)
        self.assertEqual(ctrl.predict((1,)), 2)
        self.assertEqual((rules.evidence[a].hits, rules.evidence[a].misses), (3, 1))

    def test_retired_credit_restored_only_after_new_fact_and_atomic_settlement(self):
        ctrl = learner(1, min_precision=0.75, evidence_capacity=1, min_confirmations=1)
        load(ctrl, (1, 2, 3, 4))
        rules = ctrl.rules
        a = PointerPath(-1, (1,))
        for _ in range(3):
            teach(ctrl, (1,), 2)
        teach(ctrl, (1,), 3)
        self.assertEqual(rules.evidence_archive[a].hits, 2)
        ctrl.forecast((1,), learn=True)
        frozen = pickle.dumps((rules.evidence, rules.evidence_archive))
        with patch.object(rules, "_prune", side_effect=RuntimeError("abort")):
            with self.assertRaises(RuntimeError):
                ctrl.observe_result((1,), 2)
        self.assertEqual(frozen, pickle.dumps((rules.evidence, rules.evidence_archive)))
        ctrl.observe_result((1,), 2)
        self.assertTrue(rules.evidence[a].needs_recheck)
        self.assertIsNone(ctrl.predict((1,)))
        teach(ctrl, (1,), 2)
        self.assertEqual(ctrl.predict((1,)), 2)
        self.assertFalse(rules.evidence[a].needs_recheck)
        self.assertNotIn(a, rules.evidence_archive)
        self.assertLessEqual(len(rules.evidence_archive), 1)

    def test_invalid_budgets(self):
        for kwargs in ({"max_guards_per_hop": 0}, {"max_guards_per_hop": True},
                       {"evidence_capacity": -1}, {"evidence_capacity": 1.5},
                       {"context_priority": 1}, {"balanced_frontier": 2}):
            with self.assertRaises(ValueError):
                PointerSearchConfig(**kwargs)
