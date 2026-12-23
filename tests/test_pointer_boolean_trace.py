import unittest

from core.arch import pointer_search as ps
from probes.pointer_boolean_trace import run


class BooleanTraceTests(unittest.TestCase):
    def test_stopped_search_keeps_shadow_out_of_learning(self):
        derive = ps.derive
        case = run(27)
        self.assertIs(ps.derive, derive)
        row = case["steps"][2]
        self.assertFalse(row["trials"]["y⊕q"])
        self.assertIn("y⊕q", row["removed"])
        self.assertEqual(row["stats"]["derive_work"], 14)
        shadow = row["shadow_continuation"]
        self.assertLessEqual(shadow["work"]["derive_work"], shadow["remaining"])
        self.assertEqual(shadow["table_hits"]["x⊕(y⊕q)"], 8)
        self.assertEqual(shadow["table_hits"]["y⊕(y⊕q)"], 4)
        self.assertNotIn("x⊕(y⊕q)", case["table_hits"])
        self.assertEqual(case["held"]["abstain"], 128)

    def test_waiting_predictions_never_become_trials(self):
        case = run(17)
        parent = "x⊕(y⊕q)"
        proposal = case["steps"][9]
        self.assertEqual(proposal["replay"][parent], 8)
        self.assertIn(parent, proposal["waiting"])
        self.assertNotIn(parent, proposal["shadow_waiting"])
        for row in case["steps"][10:]:
            self.assertIs(row["shadow_waiting"][parent], row["actual"])
            self.assertNotIn(parent, row["trials"])
            self.assertNotIn(parent, row["votes"])

    def test_verification_precedes_admission_and_actual_use(self):
        rows = run(7)["steps"]
        parent = "y⊕(x⊕q)"
        self.assertIn(parent, rows[3]["proposed"])
        self.assertTrue(rows[5]["pool"][parent]["verified"])
        self.assertFalse(rows[5]["pool"][parent]["usage"]["admitted"])
        self.assertTrue(rows[6]["pool"][parent]["usage"]["admitted"])
        self.assertNotIn(parent, rows[6]["votes"])
        self.assertEqual(rows[7]["issued"], parent)
