import pickle
import unittest
from dataclasses import replace

from core.arch import PointerSearchConfig
from probes.structural_memory_probe import controller, episodes, mount, observe, transfer


class StructuralMemoryTests(unittest.TestCase):
    def setUp(self):
        self.a, self.shared, self.b, self.ta, self.tb = episodes(1001)

    def test_private_operands_are_not_votes_and_enable_transfer(self):
        report = transfer(self.shared, self.b, self.ta, self.tb, "on")
        self.assertEqual(report["before"]["abstain"], 32)
        self.assertTrue(report["expressions"])
        self.assertEqual(report["after"]["reused"], 32)
        self.assertEqual(report["after"]["correct"], 32)
        self.assertFalse(any(step["active"] for step in report["first"]))
        self.assertEqual([bool(step["active"]) for step in report["second"][:3]],
                         [False, False, True])
        for mode in ("off", "blocked"):
            control = transfer(self.shared, self.b, self.ta, self.tb, mode)
            self.assertEqual(control["after"]["abstain"], 32)

    def test_discovery_and_repeated_pairs_do_not_count_as_new_evidence(self):
        model = controller(True)
        case = self.shared[0]
        observe(model, case)
        bank = model.rules.structure
        original = set(bank.candidates)
        self.assertTrue(original)
        for i in range(9):
            # New query, outcome, record identities and order, same points.
            rows = ((-10-i, case.rows[0][1]),
                    *((p, -50-i) for p, _ in case.rows[1:]))
            observe(model, replace(case, rows=rows, query=-10-i, answer=-50-i,
                                   order=case.order[::-1]))
        self.assertFalse(bank.roots)
        self.assertTrue(all(s.hits == 0 for s in bank.candidates.values()))

    def test_cancellation_frozen_reads_and_invalid_settlement(self):
        model = controller(True, confirmations=1)
        observe(model, self.shared[0])
        bank = model.rules.structure
        c = self.shared[1]
        mount(model, c.rows, c.order)
        saved = pickle.dumps(model.rules)
        self.assertIsNone(model.predict([c.query]))
        self.assertEqual(saved, pickle.dumps(model.rules))
        model.forecast([c.query], learn=True)
        with self.assertRaises(ValueError):
            model.observe_result([c.query+1], c.answer)
        model.begin_episode()
        self.assertEqual(saved, pickle.dumps(model.rules))
        self.assertEqual(bank.step, 1)
        self.assertFalse(bank.roots)

    def test_structural_observation_survives_wrong_outcome_and_path_removal(self):
        model = controller(True, confirmations=2)
        observe(model, self.shared[0])
        for c in self.shared[1:3]:
            observe(model, replace(c, answer=-1))
        rules = model.rules
        self.assertTrue(rules.structure.roots)
        self.assertFalse(rules.concepts.roots)
        self.assertTrue(any(s.misses == 2 for s in rules.evidence.values()))
        prior = set(rules.structure.roots)
        rules.evidence.clear()
        observe(model, replace(self.shared[3], answer=-1))
        self.assertFalse(rules.evidence)
        self.assertTrue(prior <= rules.concepts.nodes.keys())
        self.assertFalse(rules.concepts.roots)
        for c in self.b:
            observe(model, c)
        self.assertTrue(rules.concepts.roots)
        self.assertTrue(prior.intersection(k for k, _ in rules.concepts.snapshot(
            rules.concepts.roots)["nodes"]))

    def test_capacity_and_config(self):
        with self.assertRaises(ValueError):
            PointerSearchConfig(structure_width=1)
        with self.assertRaises(ValueError):
            PointerSearchConfig(structure_confirmations=0)
        model = controller(True)
        for case in self.shared + self.b:
            step = observe(model, case)
            rules = model.rules
            self.assertLessEqual(step["terms"], 400)
            self.assertLessEqual(len(rules.structure.roots), 6)
            self.assertLessEqual(len(rules.structure.candidates), 32)
            self.assertLessEqual(len(rules.evidence), 32)
            self.assertTrue(set(rules.structure.roots) <= rules.concepts.nodes.keys())

    def test_no_unique_pair_no_structural_credit(self):
        from core.arch.relay_structure import StructuralMemory
        import numpy as np

        keys = (b"a", b"b", b"c", b"d")
        for values, anchors in (((1, 1, 1, 2), (0,)),
                                ((1, 2, 3, 4), (0,)),
                                ((1, 1, 2, 2), (0, 2))):
            self.assertEqual(StructuralMemory.partner(np.array(values), anchors, keys), ())
        self.assertEqual(StructuralMemory.partner(np.array([1, 1, 2, 2]), (1,), keys),
                         (b"a", b"b"))

    def test_structural_evidence_is_independent_of_later_tree_mutations(self):
        model = controller(True, confirmations=1)
        observe(model, self.shared[0])
        c = self.shared[1]
        mount(model, c.rows, c.order)
        model.forecast([c.query], learn=True)
        model.focus(model.remember_leaf((1, 2)))
        model.observe_result([c.query], c.answer)
        self.assertTrue(model.rules.structure.roots)
        self.assertFalse(model.rules.concepts.roots)
