import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

from core.arch import PointerPath, PointerSearchConfig, ReferenceRuleController
from core.arch.pointer_search import _fronts, _Walk


class PointerFrontierTests(unittest.TestCase):
    @staticmethod
    def train(balanced, *, beam, allowance):
        cfg = PointerSearchConfig(
            max_hops=1, beam=beam, min_confirmations=1,
            max_expansions=allowance, balanced_frontier=balanced,
        )
        ctrl = ReferenceRuleController(path_search=cfg)
        for i in range(3):
            ctrl.begin_episode()
            rare, answer = 2 * i + 10, 2 * i + 11
            rows = [(1, 2)] * 12 + [(rare, answer)]
            ctrl.focus(ctrl.group([ctrl.remember_leaf(row) for row in rows]))
            ctx = (rare, 1)
            pred = ctrl.forecast(ctx, learn=i < 2)
            if i < 2:
                ctrl.observe_result(ctx, answer)
        return pred

    def test_rare_anchor_can_be_learned_under_either_budget_limit(self):
        for beam, allowance in ((1, 100), (32, 4)):
            with self.subTest(beam=beam, allowance=allowance):
                limits = dict(beam=beam, allowance=allowance)
                self.assertIsNone(self.train(False, **limits).path)
                pred = self.train(True, **limits)
                self.assertEqual(pred.path, PointerPath(-2, (1,)))
                self.assertEqual(pred.value, 15)

    @staticmethod
    def fronts(rows, query, *, beam, allowance, depth, balanced=True, priority=False):
        visits = Counter()

        class Record:
            def __init__(self, node):
                self.node = node

            def __iter__(self):
                for token in rows[self.node]:
                    visits[self.node] += 1
                    yield token

        index = defaultdict(list)
        for node, row in enumerate(rows):
            for pos, token in enumerate(row):
                if token is not None:
                    index[token].append((node, pos))
        snap = SimpleNamespace(index=index, records=[Record(i) for i in range(len(rows))])
        cfg = PointerSearchConfig(beam=beam, max_hops=depth, balanced_frontier=balanced,
                                  context_priority=priority)
        starts = [_Walk(-i, (token,)) for i, token in enumerate(reversed(query), 1)]
        return _fronts(snap, starts, depth, cfg, allowance), visits

    def test_failed_scans_still_count_and_idle_budget_is_reused(self):
        rows = [(1, None, 1), (2, None, 3)]
        layers, visits = self.fronts(rows, (2, 1), beam=4, allowance=4, depth=2)
        self.assertEqual(visits, {0: 2, 1: 2})
        self.assertEqual(layers[1], [])
        layers, visits = self.fronts(rows, (2, 1), beam=4, allowance=8, depth=2)
        self.assertEqual(visits, {0: 5, 1: 3})
        self.assertEqual([w.values for w in layers[1]], [(2, 3)])

    def test_beam_follows_positions_across_hops_even_for_equal_tokens(self):
        rows = [(1, 2, 3), (2, 4, 5), (3, 6, 7)]
        layers, visits = self.fronts(rows, (1, 1), beam=2, allowance=12, depth=2)
        self.assertEqual(sum(visits.values()), 12)
        self.assertEqual(len(layers), 3)
        for layer in layers[1:]:
            self.assertEqual([w.query for w in layer], [-1, -2])

    def test_single_hop_prefers_aligned_occurrences_and_nearby_targets(self):
        # Both records share the last query token. Only the second record
        # agrees with the rest of the query at the same relative shift.
        rows = [(3, 4), (1, 5, 3)]
        settings = dict(beam=1, allowance=12, depth=1, balanced=False)
        legacy, visits = self.fronts(rows, (1, 2, 3), **settings)
        ranked, new_visits = self.fronts(rows, (1, 2, 3), priority=True, **settings)
        self.assertEqual(visits, new_visits)
        self.assertNotEqual(legacy[1][0].values[-1], 5)
        self.assertEqual(ranked[1][0].values[-1], 5)
        self.assertEqual(ranked[1][0].trace[0].record, 1)

    def test_context_priority_preserves_multi_hop_bridge_order(self):
        rows = [(1, 2, 3), (3, 4)]
        settings = dict(beam=1, allowance=5, depth=2)
        reference = self.fronts(rows, (1,), **settings)
        self.assertEqual(reference[0][-1][0].values, (1, 3, 4))
        self.assertEqual(reference, self.fronts(rows, (1,), priority=True, **settings))

    def test_frontier_flags_reject_numeric_values(self):
        with self.assertRaises(ValueError):
            PointerSearchConfig(balanced_frontier=1)
        with self.assertRaises(ValueError):
            PointerSearchConfig(context_priority=1)
