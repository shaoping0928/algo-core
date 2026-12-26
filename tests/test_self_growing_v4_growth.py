"""Independent operands can win trial budget, never bypass confirmation."""
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent, edits


def samples(seed, count):
    for x in np.random.default_rng(seed).uniform(-1.5, 1.5, (count, 5)):
        a, b, c, d, e = x
        yield x, ((a*b)**2 + d)*c + e


def prime(*, corrupt=False, **limits):
    ag = UnifiedSelfGrowingAgent(list("abcde"), ("out", "other"), seed=11,
                                 activity_config=ActivityConfig(independent_growth=True, **limits))
    for i, (x, y) in enumerate(samples(11, 72)):
        ag.settle(ag.predict(x), {"out": -100. if corrupt and i >= 54 else y}, allow_edits=False)
    return ag


class TestIndependentGrowth(unittest.TestCase):
    def test_fit_only_then_one_validation(self):
        proposals = []
        for changed in (False, True):
            ag = prime(corrupt=changed)
            register = ag.editor._register_stateless_candidate
            with patch.object(ag.editor, "_register_stateless_candidate", wraps=register) as spy:
                node = ag.editor._edit_compose("out")
            self.assertEqual(spy.call_count, 1)
            proposals.append(spy.call_args.args[2:5])
            self.assertEqual(node is None, changed)
            self.assertFalse(ag.graph.active_nodes())
            self.assertFalse(any(s.credit for s in ag.activity.sites["out"].values()))
        self.assertEqual(proposals[0], proposals[1])

    def test_nested_operand_credited_and_recomputed_from_allowed_sources(self):
        ag = prime()
        node = ag.editor._edit_compose("out")
        for x, y in samples(12, ag.kernel.config.min_shadow_trials):
            receipt = ag.predict(x)
            self.assertIsNone(receipt.chosen_nodes["out"])
            self.assertAlmostEqual(receipt.shadow_preds["out"][node.node_id], y)
            ag.settle(receipt, {"out": y}, allow_edits=False)
        self.assertTrue(node.is_active)
        pool = ag.activity.sites["out"]
        parts = [s.expr for s in pool.values() if s.credit > 0 and s.expr.kind == "call"
                 and set(s.expr.referenced_vars()) == {"a", "b"} and s.expr.value == "sq"]
        self.assertTrue(parts)
        for x, _ in samples(71, 72):
            y = (x[0]*x[1])**2
            ag.settle(ag.predict(x), {"other": y}, allow_edits=False)
        ag.editor.forbidden_inputs_by_port["other"] = ("c",)
        other = ag.editor._edit_compose("other")
        self.assertGreater(ag.activity.transferred, 0)
        self.assertEqual(other.expr_tree.canonical_key(), parts[0].canonical_key())
        self.assertEqual(other.status, "shadow")
        # Later exclusion also applies to another port's verified constituents.
        ag.editor.forbidden_inputs_by_port["other"] = ("b",)
        with patch.object(edits, "_eval_expr_batch", wraps=edits._eval_expr_batch) as spy:
            ag.editor._edit_compose("other")
        self.assertTrue(spy.called)
        self.assertFalse(any("b" in c.args[0].referenced_vars() for c in spy.call_args_list))

    def test_matched_operands_rejected_on_later_data(self):
        ag = prime()
        node = ag.editor._edit_compose("out")
        for x, _ in samples(141, ag.kernel.config.min_shadow_trials):
            ag.settle(ag.predict(x), {"out": 0.}, allow_edits=False)
        self.assertNotIn(node.node_id, ag.graph.nodes)
        self.assertFalse(any(s.credit > 0 for s in ag.activity.sites["out"].values()))
        self.assertEqual(ag.activity.rejected, 1)

    def test_verified_program_exposes_parts_only_while_readable_and_useful(self):
        ag = prime()
        node = ag.editor._edit_compose("out")
        for x, y in samples(18, 42):
            ag.settle(ag.predict(x), {"out": y}, allow_edits=False)
        self.assertEqual(node.status, "consolidated")
        ag.activity.sites.clear()
        def parts(mat):
            return [s for _, s in ag.activity._shared_sites("other", mat, ag.kernel)]
        self.assertFalse(parts({}))
        found = parts({node.node_id: np.zeros(1)})
        self.assertTrue(any(s.expr.value == "sq" for s in found))
        self.assertTrue(all(s.credit == 0. for s in found))
        self.assertFalse(ag.activity.sites)
        node.live_window_gains = [-1.]
        self.assertFalse(parts({node.node_id: np.zeros(1)}))

    def test_bounded_charged_backoff_and_retry(self):
        ag = prime(capacity=9, trial_budget=32)
        field = ag.activity
        for _ in range(14):
            ag.editor._edit_compose("out")
            self.assertLessEqual(len(field.sites["out"]), 9)
        self.assertGreater(field.match_searches, 1)
        self.assertLess(field.match_searches, field.searches)
        self.assertGreater(field.associations, field.contexts)
        rows = [r for r in ag.kernel.ledger.records.values() if r.kind == "activity"]
        self.assertEqual(len(rows), field.searches)
        for r in rows:
            self.assertLessEqual(r.details["trials"], r.details["budget"])
            self.assertLessEqual(r.details["budget"], 32)
            self.assertGreaterEqual(r.cost, r.details["trials"] * ag.kernel.config.trial_cost
                                    + r.details["contexts"] * ag.kernel.config.tape_step_cost)


if __name__ == "__main__":
    unittest.main()
