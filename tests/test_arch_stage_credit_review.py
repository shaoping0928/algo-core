"""Cross-partition evidence must not grant credit for missing decisions."""
from copy import deepcopy
from dataclasses import replace
import pickle
import unittest

import numpy as np

from core.arch.stage_bridge import PassageCredit
from probes.joint_p0_credit_check import fixture, probe


class StageCreditReviewTests(unittest.TestCase):
    def test_held_entry_never_overwrites_an_observed_failure(self):
        row = probe("failed_attempt")
        self.assertFalse(row["eligible_at_positive_entry"])
        self.assertIsNone(row["offline_hit"])
        self.assertEqual(row["new_before"]["attempts"], 1)
        self.assertEqual(row["new_before"], row["new_after"])
        self.assertEqual(row["price_at_zero"], 0.)
        self.assertEqual(row["cross_partition_hints"], [0, 0, 0])
        self.assertFalse(row["cross_partition_credit_changed"])

    def test_same_partition_different_threshold_cannot_inherit(self):
        b, _, _, _, paths, _ = fixture("arrival_only")
        original = b.passage_credit.copy()
        b._revalidate_credit(paths)
        b._revalidate_credit(tuple(replace(p, origin=(i+8, 0)) for i, p in enumerate(paths)))
        self.assertFalse(b._credit_review.trials)
        self.assertEqual(b.passage_credit, original)

    def test_shared_column_never_reads_projection_or_post_crossing(self):
        self.assertEqual(probe("shared_column")["cross_partition_hints"], [0, 0, 0])
        b, edge, old, _, paths, _ = fixture("shared_column")
        terms = edge.condition.terms
        segment = b.memory.segments[0]
        self.assertFalse(b._segment_hit(segment, paths, terms, pre_exit=True))
        self.assertFalse(b.test_demand(edge, np.array([[.4, 0.]]))[0])
        # The same index would be out of bounds in an unprojected snapshot.
        # A shared input is computed from the raw values in either layout.
        b._lead_proj = None
        steps = list(paths[0].steps)
        last = steps[1]
        steps[1] = replace(last, readings=((0, 0.), (1, -.4)))
        held = (replace(paths[0], steps=tuple(steps)),)
        self.assertTrue(b._segment_hit(segment, held, terms, pre_exit=True))
        self.assertTrue(b.test_demand(edge, np.array([[0., -.4]]))[0])
        steps[1] = replace(last, next_readings=((0, 1.1), (1, -.4)))
        late = (replace(paths[0], steps=tuple(steps)),)
        self.assertFalse(b._segment_hit(segment, late, terms, pre_exit=True))
        self.assertEqual(set(b.passage_credit), {old})

    def test_only_nonterminal_crossing_can_realize_an_ordinary_goal(self):
        row = probe("arrival_only")
        self.assertEqual(row["online_matches"], [False, False, True])
        self.assertTrue(row["offline_hit"])
        self.assertEqual(row["live_credit"]["realized"], 1)
        self.assertEqual(row["cross_partition_hints"], [0, 1, 0])
        self.assertFalse(row["cross_partition_credit_changed"])
        b, _, _, _, paths, _ = fixture("arrival_only")
        steps = list(paths[0].steps)
        steps[1] = replace(steps[1], role="terminal")
        terminal = (replace(paths[0], steps=tuple(steps)),)
        self.assertFalse(b._segment_hit(b.memory.segments[0], terminal,
                                        ((0, True, False, .25),), pre_exit=False))

    def test_hints_use_only_unique_new_intact_episodes_and_current_revision(self):
        b, edge, _, _, paths, _ = fixture("arrival_only")
        b._jump_thresholds[0] = .6
        b._revalidate_credit(paths)
        # The first two are duplicates, one is clipped, one is anonymous.
        bad = tuple(replace(p, origin=o) for p, o in zip(
            paths, [(8, 0), (8, 0), (9, 1), None, (10, 0), (11, 0), (12, 0), (13, 0)]))
        self.assertEqual(b._revalidate_credit(bad), 0)
        self.assertEqual(next(iter(b._credit_review.trials.values())).hits, 0)
        fresh = tuple(replace(p, origin=(i+14, 0)) for i, p in enumerate(paths))
        with b.evaluation():
            self.assertEqual(b._revalidate_credit(fresh), 0)
        self.assertEqual(b._revalidate_credit(fresh), 1)
        self.assertEqual(len(b.credit_hints), 1)
        b._stage_edges["start"] = [replace(edge, threshold=.3)]
        newer = tuple(replace(p, origin=(i+22, 0)) for i, p in enumerate(paths))
        self.assertEqual(b._revalidate_credit(newer), 0)
        self.assertFalse(b.credit_hints)
        b.reset_stream()
        self.assertFalse(b._credit_review.trials)
        self.assertIsNone(b._credit_review.last_episode)

    def test_snapshots_quarantine_only_legacy_mixed_counts(self):
        b, _, _, new, _, _ = fixture("failed_attempt")
        expected = b.passage_credit.copy()
        del b._credit_review, b.credit_revalidations, b.legacy_passage_credit, b._matched_arrivals
        clean = pickle.loads(pickle.dumps(b))
        self.assertEqual(clean.passage_credit, expected)
        self.assertEqual(clean.credit_revalidations, 0)
        self.assertFalse(clean.credit_hints)
        b.credit_revalidations = 1
        recovered = pickle.loads(pickle.dumps(b))
        self.assertEqual(recovered.legacy_passage_credit, expected)
        self.assertFalse(recovered.passage_credit)
        recovered.passage_credit[new] = PassageCredit(3, 3, 3)
        recovered.credit_revalidations = 1
        for current in (deepcopy(recovered), pickle.loads(pickle.dumps(recovered))):
            self.assertEqual(current.legacy_passage_credit, expected)
            self.assertEqual(current.passage_credit[new], PassageCredit(3, 3, 3))


if __name__ == "__main__":
    unittest.main()
