from dataclasses import replace
import pickle
import unittest

from core.arch import RegisterConfig, Signal
from probes.register_compression import Partition, audit, outcomes, shadow_scores
from tests.test_decision_registers import build


class RegisterCompressionTests(unittest.TestCase):
    def test_match_action_and_joint_support_before_classifying(self):
        p = Partition()
        p.add("a", "u", 0, 1.)
        p.add("b", "v", 0, 0.)
        p.add("b", "u", 1, 0.)
        self.assertEqual(p.compare("a", "u", 0)[0], "one_to_one")
        self.assertEqual(p.compare("b", "u", 0), ("unsupported", None))
        self.assertEqual(p.compare("a", "u", 1), ("unsupported", None))
        p.add("b", "u", 0, 0.)
        self.assertEqual(p.compare("a", "u", 0), ("merge", [(1, 1.), (2, .5), (1, 1.)]))
        self.assertEqual(p.compare("b", "u", 0)[0], "mixed")
        self.assertEqual(p.compare("b", "v", 0)[0], "split")
        self.assertEqual(p.compare("b", "u", 1)[0], "one_to_one")

    def test_compare_is_read_only_and_uses_real_returns(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=True, feedback="observe"),
                  gamma=.5)
        train = m.fit(m.collect_round(48))
        later = m.encode_transitions(m.collect_round(12))
        later[5] = replace(later[5], signal=Signal(dopamine=1., done=True))
        data = (train, later, m.value)
        snapshot = pickle.dumps(data)
        rr = list(outcomes(later, m.value))
        self.assertEqual([y for _, y in rr[:6]], [1., .5, .25, .125, .0625, .03125])
        report = audit(train, later, m.value, m.value)
        self.assertEqual(report["groups"]["all"]["n"], 12)
        self.assertEqual(report["groups"]["terminal"]["n"], 2)
        self.assertEqual(report["merges"], {})
        self.assertEqual(shadow_scores(report), dict(partition=0., whole_q=0.))
        self.assertEqual(snapshot, pickle.dumps(data))

    def test_reject_overlapping_or_incomplete_windows(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=True))
        train = m.fit(m.collect_round(24))
        later = m.encode_transitions(m.collect_round(12))
        with self.assertRaisesRegex(ValueError, "strictly later"):
            audit(train, train, m.value, m.value)
        for bad in [later[1:], later[:-1], later + later[-1:]]:
            with self.assertRaisesRegex(ValueError, "complete episodes"):
                audit(train, bad, m.value, m.value)
        reconstructed = m.value.state_map.reinterpret(later)
        with self.assertRaisesRegex(ValueError, "original experiences"):
            audit(train, reconstructed, m.value, m.value)

    def test_partition_score_excludes_changes_to_q_without_changed_groups(self):
        totals = dict(old_sq=1., new_sq=.5, old_pool=0., new_pool=.2)
        result = shadow_scores({"groups": {"all": totals}})
        self.assertEqual(result, dict(partition=-.2, whole_q=.5))
