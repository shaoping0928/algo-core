from copy import deepcopy
from dataclasses import replace
import json
from numbers import Real
import unittest

from core.arch.property_library import PropertyLibrary
from core.arch.rule_archive import StoredExpression, _slots


CHILD = ("sub", "x1", "x3")
PARENT = ("add", CHILD, ("mul", "x6", 0.125))


def item(term, name="rule", *, version=1, step=12, revision=0):
    slots = tuple((k, Real) for k in dict.fromkeys(_slots(term)))
    return StoredExpression((name, version), step, revision, term, slots, Real)


def donor(parent=PARENT):
    bank = PropertyLibrary()
    bank.remember(item(CHILD, "child"), 1, 2, 7)
    bank.remember(item(parent, "parent", step=25), 1, 2, 7)
    return bank


class PropertyLibraryTests(unittest.TestCase):
    def test_both_orders_independent_verification_and_duplicate_uses(self):
        bank = PropertyLibrary()
        parent = item(PARENT, "parent")
        self.assertTrue(bank.remember(parent, 1, 2, 7))
        self.assertFalse(bank.remember(parent, 1, 2, 7))
        self.assertFalse(bank.extensions(2, 7, 1))
        bank.remember(item(CHILD, "child", step=23), 1, 2, 7)
        ext, = bank.extensions(2, 7, 1)
        self.assertEqual((ext.term, ext.child, ext.source, ext.index, ext.coord, ext.stored_step),
                         (PARENT, CHILD, ("parent", 1), 0, 1, 23))
        self.assertFalse(ext.imported)
        bank.remember(item(("mul", CHILD, CHILD), "square"), 1, 2, 7)
        bank.remember(item(("mul", "x6", 0.125), "other"), 1, 2, 7)
        terms = bank.extensions(2, 7, 1)
        self.assertEqual(len(terms), 4)
        self.assertEqual(len({ext.key for ext in terms}), 4)
        self.assertEqual({e.index for e in terms if e.source[0] == "square"}, {0, 1})
        self.assertEqual(bank.summary()["properties"], 2)
        self.assertEqual(bank.summary()["extensions"], 4)
        self.assertEqual([bank.extensions(2, 7, 1, limit=1, turn=i)[0] for i in range(4)],
                         list(terms))
        with self.assertRaises(AttributeError):
            ext.index = 1

    def test_lag_action_and_baseline_are_roles_not_absolute_slots(self):
        parent = ("sub", ("add", "x5", "baseline"), PARENT)
        bank = donor()
        bank.remember(item(parent, "late"), 1, 2, 7)
        destination = PropertyLibrary()
        self.assertEqual(destination.merge(bank), 2)
        self.assertEqual(destination.merge(bank), 0)
        short, = destination.extensions(3, 7, 2)
        self.assertEqual(short.term, ("add", ("sub", "x2", "x5"), ("mul", "x6", 0.125)))
        self.assertEqual(destination.extensions(3, 4, 2), ())
        short, long = destination.extensions(3, 10, 0)
        self.assertTrue(short.imported and long.imported)
        self.assertEqual(short.term, ("add", ("sub", "x0", "x3"), ("mul", "x9", 0.125)))
        self.assertEqual(long.term, ("sub", ("add", "x6", "baseline"), short.term))
        self.assertEqual(long.child, short.term)
        self.assertEqual(long.index, 1)
        self.assertEqual(short.key, bank.extensions(2, 7, 1)[0].key)
        self.assertEqual(short.stored_step, 25)
        self.assertEqual(destination.summary()["imported"], 2)
        self.assertIsNot(destination.graph.nodes[0], bank.graph.nodes[0])
        bank.graph.nodes[0].links.clear()
        self.assertEqual(len(destination.extensions(3, 10, 0)), 2)

    def test_other_inputs_are_scoped_to_the_same_local_layout(self):
        bank = donor(("add", CHILD, "x0"))
        self.assertEqual(len(bank.extensions(2, 7, 1)), 1)
        self.assertFalse(bank.extensions(2, 7, 0))
        self.assertFalse(bank.extensions(2, 9, 1))
        self.assertFalse(bank.extensions(3, 7, 1))
        other = PropertyLibrary()
        self.assertEqual(other.merge(bank), 0)
        self.assertFalse(other.extensions(2, 7, 1))
        # Reusing a key from a different coordinate cannot finish a local pair.
        other.remember(item(PARENT, "parent"), 1, 2, 7)
        other.remember(item(CHILD, "child"), 0, 2, 7)
        self.assertEqual(other.summary()["extensions"], 0)

    def test_imported_endpoints_do_not_complete_other_donors_or_local_trials(self):
        a = donor()
        b = PropertyLibrary()
        b.remember(item(("sub", CHILD, "x1"), "parent"), 1, 2, 7)
        b.merge(a)
        self.assertEqual(b.summary()["extensions"], 1)
        b.remember(item(CHILD, "mine"), 1, 2, 7)
        self.assertEqual(b.summary()["extensions"], 2)
        self.assertEqual(sum(e.imported for e in b.extensions(2, 7, 1)), 1)
        c = PropertyLibrary()
        c.merge(b)
        c.merge(a)
        self.assertEqual(c.summary()["extensions"], 2)

    def test_collision_and_round_trip(self):
        a, b = donor(), donor(("add", CHILD, ("mul", "x6", 0.12500000001)))
        bank = PropertyLibrary()
        bank.merge(a)
        bank.merge(b)
        self.assertEqual(len({e.key for e in bank.extensions(2, 7, 1)}), 2)
        bank.remember(item(CHILD, "local"), 1, 2, 7)
        state = json.loads(json.dumps(bank.snapshot(), allow_nan=False))
        recovered = PropertyLibrary.restore(state)
        self.assertEqual(bank.snapshot(), recovered.snapshot())
        self.assertEqual(bank.extensions(2, 7, 1), recovered.extensions(2, 7, 1))
        recovered.remember(item(PARENT, "local-parent", version=2), 1, 2, 7)
        self.assertEqual(recovered.summary()["extensions"], 3)
        self.assertEqual(bank.summary()["extensions"], 2)
        state["rules"][0][1]["term"].clear()
        self.assertEqual(recovered.summary()["extensions"], 3)

    def test_identity_is_versioned_and_independent_of_graph_addresses(self):
        a, b = donor(), PropertyLibrary()
        b.remember(item(PARENT, "parent", step=25), 1, 2, 7)
        b.remember(item(CHILD, "child"), 1, 2, 7)
        self.assertEqual(a.extensions(2, 7, 1), b.extensions(2, 7, 1))
        b.remember(item(PARENT, "parent", step=25, version=2), 1, 2, 7)
        one, two = b.extensions(2, 7, 1)
        self.assertNotEqual(one.key, two.key)
        # A mutable address from a different graph is never a valid import.
        b.graph.nodes[0].links.append(("extension:45", 999))
        self.assertEqual(a.merge(b), 1)
        self.assertEqual({e.key for e in a.extensions(2, 7, 1)}, {one.key, two.key})

    def test_reject_invalid_terms_slots_metadata_and_references(self):
        bank = donor()
        self.assertFalse(bank.remember(item(("div", CHILD, "x1")), 1, 2, 7))
        self.assertFalse(bank.remember(replace(item(CHILD), source_target=0), 1, 2, 7))
        self.assertFalse(bank.remember(replace(item(CHILD), source_frame=3), 1, 2, 7))
        state = bank.snapshot()
        for term in (["unknown", "x1"], ["copy", "x1", "x3"], ["copy", "x7"],
                     ["copy", "x03"], ["copy", "x-1"], ["copy", "x²"], ["copy", True],
                     ["copy", float("nan")], ["copy", float("inf")], ["div", "x1", "x3"],
                     ["copy", ["copy"]], ["read", "x0"]):
            bad = deepcopy(state)
            bad["rules"][0][1]["term"] = term
            with self.subTest(term=term), self.assertRaises(ValueError):
                PropertyLibrary.restore(bad)
        for update in (dict(source=["id", True]), dict(stored_step=0),
                       dict(revision=-1), dict(dim=3, coord=3), dict(width=8),
                       dict(credit=100), dict(term=["sub", "x1", "x5"])):
            bad = deepcopy(state)
            bad["rules"][0][1].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                PropertyLibrary.restore(bad)
        foreign = PropertyLibrary()
        foreign.merge(bank)
        for change in ((0, "missing"), (1, "missing"), (2, -1), (2, 1), (2, True)):
            bad = foreign.snapshot()
            bad["imports"][0][change[0]] = change[1]
            with self.assertRaises(ValueError):
                PropertyLibrary.restore(bad)

    def test_reimport_larger_donor_is_idempotent(self):
        source = donor()
        source.remember(item(("add", CHILD, "baseline"), "other"), 1, 2, 7)
        target = PropertyLibrary(capacity=2)
        self.assertEqual(target.merge(source), 1)
        snapshot = target.snapshot()
        self.assertEqual(target.merge(source), 0)
        self.assertEqual(snapshot, target.snapshot())
        self.assertEqual(len(target.extensions(1, 3, 0)), 1)

    def test_limit_drops_stale_links_without_reusing_a_graph_id(self):
        bank = PropertyLibrary(capacity=3)
        bank.merge(donor())
        bank.remember(item(("copy", "x1"), "a"), 1, 2, 7)
        bank.remember(item(("copy", "x3"), "b"), 1, 2, 7)
        self.assertLessEqual(bank.summary()["nodes"], 3)
        self.assertEqual(bank.summary()["imported"], 0)
        self.assertFalse(bank.extensions(2, 7, 1))
        bank.remember(item(("add", ("copy", "x1"), "x1"), "c"), 1, 2, 7)
        ext, = bank.extensions(2, 7, 1)
        self.assertEqual(ext.child, ("copy", "x1"))
        self.assertEqual(ext.source, ("c", 1))
