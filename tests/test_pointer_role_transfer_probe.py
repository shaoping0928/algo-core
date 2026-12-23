import unittest
from unittest.mock import patch

from probes import pointer_role_transfer as probe


class PointerRoleTransferProbeTests(unittest.TestCase):
    def test_distractor_changes_only_the_existence_of_an_extra_record(self):
        rows, query, _ = next(probe._samples(7, "product", 1))
        key = (7, 1, 4)
        layouts = {k: (r, q) for k, r, q in probe._layouts(rows, query, key, 479)}
        for label in ("extra_first", "extra_middle", "extra_last"):
            records, ctx = layouts[label]
            self.assertEqual(records, rows)
            self.assertEqual(tuple(v for v in ctx if v != key), query)
        self.assertEqual(layouts["matched_extra"], (rows + ((key, 479),), layouts["extra_middle"][1]))
        self.assertEqual(layouts["missing_record"], (rows[:1] + rows[2:], query))
        self.assertEqual(layouts["permuted_roles"][1], (query[2], query[1], query[0], query[3]))

    def test_training_never_sees_held_keys_or_layout_changes(self):
        with patch.object(probe, "_issue", wraps=probe._issue) as issue:
            row = probe.run(7, "product", "offset", train=10, held=3)
        self.assertEqual(issue.call_count, 10 + 3 * len(row["frozen"]))
        for i, call in enumerate(issue.call_args_list):
            _, records, ctx = call.args
            self.assertEqual(call.kwargs["learn"], i < 10)
            if i < 10:
                self.assertEqual(ctx, tuple(k for k, _ in records))
                self.assertEqual(len(ctx), 4)
                self.assertEqual({k[1] for k in ctx}, {i + 1})
            else:
                self.assertTrue(all(k[1] > 10 for k in ctx))

    def test_frozen_transfer_on_clean_and_shifted_queries(self):
        for task in probe.TASKS:
            before, after = [probe.run(7, task, mode, train=12, held=8) for mode in probe.BINDINGS]
            self.assertEqual(before["example"]["records"], after["example"]["records"])
            self.assertEqual(before["example"]["target"], after["example"]["target"])
            for row in (before, after):
                for counts in row["frozen"].values():
                    self.assertEqual(sum(counts.values()), 8)
                    self.assertEqual(set(counts), set(probe.OUTCOMES))
                for layout in ("normal", "reverse_records", "extra_first"):
                    self.assertEqual(row["frozen"][layout]["correct"], 8)
                self.assertEqual(row["frozen"]["missing_record"]["abstain"], 8)
            for layout in ("extra_middle", "extra_last"):
                self.assertEqual(before["frozen"][layout]["abstain"], 8)
                self.assertEqual(after["frozen"][layout]["correct"], 8)
            self.assertEqual(after["frozen"]["matched_extra"]["abstain"], 8)
            traces = after["example"]["layouts"]
            self.assertEqual(traces["extra_middle"]["bindings"]["kkkk"], (-5, -4, -2, -1))
            self.assertIsNone(traces["matched_extra"]["bindings"]["kkkk"])
