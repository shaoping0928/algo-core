import unittest
from unittest.mock import patch

from core.arch.pointer_search import PointerSearch
from probes import pointer_condition_probe as probe


class PointerConditionProbeTests(unittest.TestCase):
    def test_holdout_keys_are_new_and_controls_change_one_factor(self):
        normal, permuted, masked, randomized = (
            list(probe._samples(7, stream, 192)) for stream in probe.STREAMS)
        keys = [set(ctx[:2]) for _, ctx, _ in normal]
        self.assertFalse(set.union(*keys[:64]) & set.union(*keys[64:]))
        self.assertTrue(any(a[2] != b[2] for a, b in zip(normal, randomized)))
        for (records, ctx, target), moved, hidden, noise in zip(normal, permuted, masked, randomized):
            self.assertEqual(hidden, (records, (*ctx[:2], "?"), target))
            self.assertEqual(moved, ([(tag, v, key) for key, tag, v in records],
                                     (ctx[2], *ctx[:2]), target))
            self.assertEqual(noise[:2], (records, ctx))
            self.assertIn(noise[2], [r[2] for r in records])

    def test_validates_whole_later_queries_without_granting_a_vote(self):
        for stream in ("alias", "permuted"):
            case = probe.run(7, stream, held=12)
            self.assertEqual(case["training"]["changed"], 0)
            self.assertEqual(case["frozen_changed"], 0)
            self.assertEqual(case["training"]["both_issued"], 62)
            self.assertGreater(case["training"]["study_actions"], 0)
            start, supported = case["milestones"][:2]
            self.assertEqual((start["status"], start["checked"]), ("validating", 0))
            self.assertEqual((supported["status"], supported["checked"]), ("supported", 16))
            self.assertEqual(supported["step"] - start["born"], 16)
            self.assertEqual(supported["blocks"], (8, 8))
            self.assertEqual(case["frozen"]["audit"]["correct"], 12)
            self.assertEqual(case["frozen"]["official"]["abstain"], 12)
            self.assertIsNone(case["first"]["answers"]["official"])
            self.assertEqual(case["first"]["official_output"], -1)

    def test_masked_cue_does_not_inherit_a_condition(self):
        row = probe.run(7, "masked", held=8)
        self.assertEqual(row["frozen"]["audit"]["abstain"], 8)
        self.assertEqual(row["frozen"]["off"], row["frozen"]["official"])
        self.assertFalse(any(m["status"] == "supported" for m in row["milestones"]))

    def test_reversal_keeps_records_and_queries_unchanged(self):
        normal = list(probe._samples(7, "alias", 256))
        changed = list(probe._samples(7, "reversal", 256))
        self.assertEqual(changed[:64], normal[:64])
        for old, new in zip(normal[64:], changed[64:]):
            self.assertEqual(old[:2], new[:2])
            self.assertEqual({old[2], new[2]}, {r[2] for r in new[0]})

    def test_obsolete_condition_rejected_before_relearning(self):
        case = probe.run(7, "reversal", train=128, held=12)
        first, accepted, retired, replacement, confirmed = case["milestones"][:5]
        self.assertEqual([event["status"] for event in case["milestones"][:5]],
                         ["validating", "supported", "rejected", "validating", "supported"])
        self.assertLessEqual(accepted["step"], 64)
        self.assertGreater(retired["step"], 64)
        self.assertEqual(retired["born"], first["born"])
        self.assertLess(min(retired["monitoring_gains"]), 0)
        self.assertGreater(replacement["born"], retired["step"])
        self.assertEqual(confirmed["step"] - replacement["born"], 16)
        self.assertEqual(case["training"]["changed"], 0)
        self.assertEqual(case["frozen_changed"], 0)
        self.assertEqual(case["frozen"]["audit"]["correct"], 12)

    def test_audit_mutation_is_detected(self):
        def mutate(rules, tree, ctx):
            rules._usage_step += 1
        with patch.object(PointerSearch, "audit_condition", mutate):
            with self.assertRaisesRegex(AssertionError, "frozen"):
                probe.run(7, "alias", train=4, held=1)
