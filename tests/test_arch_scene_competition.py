import unittest

import numpy as np

from core.arch.event_rules import _Test
from core.arch.event_relations import EventRelations
from core.arch.event_scenes import _Proposal, _alternative
from core.arch.scene_competition import SceneCompetition


def panel(*names, version=1, previous=(), threshold=.5):
    return SceneCompetition(version, [_Proposal((_Test(i, threshold, True),), {})
                                      for i in range(len(names))], names, previous)


def record(c, address, predictions, outcome, actual=None, frozen=False):
    c.observe(predictions, predictions if actual is None else actual, outcome, address, frozen)


class CompetitionTests(unittest.TestCase):
    def test_distinct_operands_hold_the_other_guard_fixed(self):
        # Three anonymous variables, two alternative relations at the end.
        relations = EventRelations(tuple(str(i) for i in range(22)), ((3, 5, -1), (3, 5, 1)))
        def t(col):
            return _Test(col, .2, True)
        old = t(1), t(2)
        for other in ((t(1), t(8)), (t(3), t(4)), (t(1),)):
            self.assertFalse(_alternative(old, other, relations, 3))
        self.assertTrue(_alternative(old, (t(20), t(1)), relations, 3))
        self.assertTrue(_alternative((t(20), t(1)), old, relations, 3))

    def test_disputes_are_prospective_one_net_vote_per_episode(self):
        c = panel("u", "v")
        for n in range(13):
            record(c, (1, n), (True, False), False)
        c.close()
        self.assertEqual(c.pairs[0, 1].episodes["win"], 1)
        # A silent rule cannot win just by avoiding alarms.
        record(c, (2, 0), (True, False), False)
        c.close()
        self.assertEqual(c.selected, 0)
        for ep in (3, 4):
            record(c, (ep, 0), (False, True), True)
            self.assertEqual(c.selected, 0)
            c.close()
        self.assertEqual(c.selected, 1)
        self.assertEqual(c.scores["misses"], 2)
        record(c, (5, 0), (False, True), True)
        self.assertEqual(c.scores["saved"], 1)
        c.close()
        for ep in range(6, 11):
            record(c, (ep, 0), (True, False), True)
            c.close()
        self.assertEqual(c.selected, 0)

    def test_direct_verification_and_competition_are_distinct(self):
        c = panel("a", "b", "c")
        for ep in range(2):
            record(c, (ep, 0), (False, True, True), True)
            c.close()
        self.assertEqual(c.eligible, [1, 2])
        self.assertTrue(c.unresolved)
        self.assertEqual(c.selected, 1)
        # One additional episode makes candidate 2 look better against
        # candidate 0, but does not settle the direct comparison.
        record(c, (2, 0), (False, False, True), True)
        c.close()
        self.assertTrue(c.unresolved)
        self.assertEqual(c.selected, 1)
        record(c, (3, 0), (False, False, True), True)
        c.close()
        self.assertFalse(c.unresolved)
        self.assertEqual(c.selected, 2)
        self.assertEqual(c.report()["direct"][0]["winner"], 1)

    def test_agreement_unknown_mismatch_and_frozen_do_not_win(self):
        c = panel("a", "b")
        for ep in range(3):
            record(c, (ep, 0), (None, None), True, actual=(True, False))
            record(c, (ep, 1), (True, True), True)
            record(c, (ep, 2), (False, True), True, actual=(True, True))
            record(c, (ep, 3), (False, True), True, actual=(False, False))
            record(c, (ep, 4), (False, True), True, frozen=True)
            c.close()
        self.assertEqual(c.selected, 0)
        counts = c.pairs[0, 1].episodes
        self.assertEqual((counts["win"], counts["loss"], counts["hit"]), (0, 0, 3))

    def test_refit_uses_exact_expression_and_latest_snapshot_only(self):
        a = panel("u", "v")
        record(a, (0, 0), (False, True), True)
        a.close()
        b = panel("u", "v", previous=[a], version=2)
        for c in (a, b):
            record(c, (1, 0), (False, True), True)
            c.close()
        c = panel("u", "v", previous=[a, b], version=3)
        self.assertEqual(c.pairs[0, 1].episodes["win"], 2)
        self.assertEqual(c.selected, 1)
        # Reversing the comparison also reverses its first counterexample.
        d = panel("v", "u", previous=[a, b, c], version=4)
        self.assertEqual(d.selected, 0)
        self.assertEqual(d.pairs[0, 1].episodes["loss"], 2)
        self.assertTrue(d.pairs[0, 1].examples["loss"]["leader"])
        e = panel("u", "v", previous=[d], version=5)
        self.assertEqual(e.pairs[0, 1].report(), c.pairs[0, 1].report())
        for fresh in (panel("u", "v", previous=[c], threshold=np.nextafter(.5, 1.)),
                      panel("u", "w", previous=[c])):
            self.assertFalse(fresh.pairs[0, 1].episodes)
            self.assertEqual(fresh.selected, 0)
