"""Generate the labels only. The audit itself must discover every formula."""
from random import Random
import unittest

from probes.property_retention_audit import HOLD, TRAIN, WARM, compare


def stream(seed, *, change=None):
    rng = Random(seed)
    for i in range(WARM+TRAIN+HOLD):
        x, previous, action = rng.uniform(-1, 1), rng.uniform(-1, 1), float(rng.randrange(3))
        offset = .04 * (action-1)
        y = 2*x-previous+offset
        if i >= WARM+32:
            if change == "extension":
                y = 2*x-previous-offset
            elif change == "whole":
                y = -y
        yield dict(x=[x, previous, action], b=[0.], y=[y],
                   version=1 if i < WARM else 2)


class PropertyRetentionAuditTests(unittest.TestCase):
    def test_recovered_knowledge_is_revalidated_after_eviction_and_refit(self):
        result = compare(17, list(stream(17)))
        local, retained = result["local"], result["retained"]
        self.assertEqual(local["property_uses"], 0)
        self.assertEqual(retained["after_interference"]["properties"]["imported"], 0)
        self.assertEqual(retained["first_original_proposal"], 32)
        self.assertEqual(retained["first_property"]["tick"], 97)
        self.assertEqual(retained["first_property"]["property"]["key"], result["key"])
        self.assertEqual(retained["first_property"]["property"]["source"],
                         result["extension"]["source"])
        self.assertGreater(min(result["checks"][0]["child_gains"]), 0)
        self.assertEqual(retained["96"]["exact"], HOLD)
        self.assertLess(local["96"]["exact"], HOLD)

    def test_obsolete_extension_does_not_displace_a_better_child(self):
        # The old composite still beats the background, but loses to its
        # own child. It should fail validation before it can compete.
        result = compare(17, list(stream(17, change="extension")))
        retained = result["retained"]
        self.assertEqual(retained["first_original_proposal"], 32)
        self.assertLess(max(result["checks"][0]["child_gains"]), 0)
        self.assertNotIn(result["extension"]["term"], retained["96"]["active"])
        self.assertEqual(retained["property_uses"], 0)
        self.assertEqual(retained["online_mse"], result["local"]["online_mse"])

    def test_two_adverse_windows_reject_a_recalled_formula(self):
        result = compare(17, list(stream(17, change="whole")))
        retained = result["retained"]
        self.assertEqual(retained["first_original_proposal"], 32)
        self.assertNotIn(result["extension"]["term"], retained["96"]["active"])
        self.assertGreater(retained.get("first_property", {}).get("tick", TRAIN+1), 97)
