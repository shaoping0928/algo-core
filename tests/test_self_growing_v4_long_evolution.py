"""The long-run probes must keep first exits, short prefixes and controls distinct."""
from unittest import TestCase
from unittest.mock import patch

from probes.self_growing import v4_residual_convergence as short
from probes.self_growing.v4_long_evolution import UNIT
from probes.self_growing.v4_long_report import _cohort
from probes.self_growing.v4_lineage_transfer import TRAIN, TEST, instance


class TestLongEvolution(TestCase):
    def test_retention_uses_first_exit_and_excludes_censored_trials(self):
        events = [
            dict(t=UNIT, events=dict(promoted=["n0"])),
            dict(t=UNIT+1, events=dict(promoted=["n1", "n2", "n3", "m0"], demoted=["n1"])),
            dict(t=UNIT+17, events=dict(demoted=["n2"])),
            dict(t=UNIT+18, events=dict(woken=["n2"])),
            dict(t=UNIT+90, events=dict(promoted=["n4"])),
        ]
        result = _cohort(events, UNIT, UNIT+100, UNIT+100)
        self.assertEqual(result["promotions"], 4)
        self.assertEqual(result["same_step"], 1)
        self.assertEqual((result["eligible_1"], result["retained_1"]), (4, 3))
        self.assertEqual((result["eligible_16"], result["retained_16"]), (3, 1))
        self.assertEqual((result["eligible_64"], result["retained_64"]), (3, 1))

    def test_long_stream_preserves_short_prefix_and_targets(self):
        if not short.bench.tasks.MATH_OP_PATH.is_file():
            self.skipTest("No local R2 data")
        a, qa = short._inputs(30)
        with patch.object(short, "_STEPS", (0, UNIT, 2 * UNIT)):
            b, qb = short._inputs(30)
        self.assertEqual(short._digest(a), short._digest(b[:UNIT]))
        self.assertEqual(short._digest(qa), short._digest(qb))
        self.assertFalse(set(tuple(x) for x, y in b) & set(tuple(x) for x, y in qb))

    def test_successive_instances_have_fresh_inputs(self):
        seen = set()
        for index in range(16):
            x, y, desc = instance(81, index)
            self.assertEqual(x.shape, (TRAIN + TEST, 6))
            self.assertEqual(len(y), TRAIN + TEST)
            self.assertEqual(desc, instance(81, index)[2])
            keys = set(map(tuple, x))
            self.assertFalse(keys & seen)
            seen |= keys
        self.assertEqual(len(seen), 16 * (TRAIN + TEST))
