from dataclasses import replace
import unittest

from core.arch import ConceptLink, PointerPath, ReferenceRuleController
from core.arch.concepts import ConceptGraph
from core.arch.feature_relay import RelayPolicy
from probes.feature_relay_probe import mount, train
from probes.structural_memory_probe import controller, episodes


class RelayOperatorCreditTests(unittest.TestCase):
    def setUp(self):
        self.graph = ConceptGraph()
        x = self.graph.add("input", value=0)
        y = self.graph.add("input", value=1)
        root = self.graph.add("sub", x, y)
        link = ConceptLink(1, root, 2)
        self.a, self.b, self.c = [PointerPath(-i, (1, 1), link=link)
                                  for i in range(1, 4)]
        self.policy = RelayPolicy()

    def test_shared_or_missing_slot_evidence_neither_rewards_nor_dilutes(self):
        self.policy.observe(self.graph, {self.a: "t"}, "t")  # legacy caller
        self.assertEqual(self.policy.credit, {"sub": (1, 1)})
        for counts in ({self.a: (1, 1)}, {self.a: (3, 3)}, {}):
            self.policy.observe(self.graph, {self.a: "t"}, "t", counts)
            self.assertEqual(self.policy.credit, {"sub": (1, 1)})

    def test_an_uninformative_hit_cannot_cancel_a_factual_miss(self):
        self.policy.observe(self.graph, {self.a: True, self.b: 1}, True,
                            {self.a: (3, 3), self.b: (1, 1)})
        self.assertEqual(self.policy.credit, {"sub": (-1, 1)})

    def test_discriminating_aliases_still_count_once_per_operator(self):
        counts = {self.a: (1, 3), self.b: (2, 3), self.c: (1, 3)}
        self.policy.observe(self.graph, {self.a: 9, self.b: 9}, 9, counts)
        self.assertEqual(self.policy.credit, {"sub": (1, 1)})
        self.policy.observe(self.graph, {self.a: 9, self.b: 9, self.c: 7}, 9, counts)
        self.assertEqual(self.policy.credit, {"sub": (1, 2)})

    def test_real_shared_terminals_preserve_structural_learning(self):
        distinct, shared, _, _, _ = episodes(301)
        template = controller(True).rules.config
        for bits in (0, 2):
            with self.subTest(bits=bits):
                cfg = replace(template, min_evidence_bits=bits)
                model = ReferenceRuleController(max_rules=32, path_search=cfg)
                train(model, shared)
                rules = model.rules
                self.assertTrue(any(s.hits for s in rules.evidence.values()))
                self.assertTrue(all(s.bits == 0 for s in rules.evidence.values()))
                self.assertFalse(rules.relay_policy.credit)
                self.assertTrue(rules.structure.roots or rules.concepts.roots)
                model = ReferenceRuleController(max_rules=32, path_search=cfg)
                train(model, distinct)
                self.assertTrue(any(total > 0 for total, _ in model.rules.relay_policy.credit.values()))
                self.assertEqual(any(s.bits > 0 for s in model.rules.evidence.values()), bool(bits))

    def test_slot_evidence_is_frozen_before_replacing_the_focus(self):
        distinct, shared, _, _, _ = episodes(301)
        model = controller(True)
        train(model, shared[:1])
        case = shared[1]
        mount(model, case.rows, case.order)
        model.forecast([case.query], learn=True)
        snapshot = model.rules.pending[0]
        self.assertTrue(snapshot.terminal_counts)
        self.assertTrue(all(n == total for n, total in snapshot.terminal_counts.values()))
        model.focus(model.group([model.remember_leaf(r) for r in distinct[1].rows]))
        model.observe_result([case.query], case.answer)
        self.assertFalse(model.rules.relay_policy.credit)
