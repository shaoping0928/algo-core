"""Same budget, fresh evidence and at most one receipt per live proposal."""
import unittest
from unittest.mock import Mock, patch

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from tests.test_self_growing_v4_passive import install


def trial(**options):
    cfg = UnifiedKernelConfig(max_active_per_port=1, min_shadow_trials=3,
                              max_shadow_per_port=1, enable_capacity_shadow=True, **options)
    a = UnifiedSelfGrowingAgent(["x", "z"], kernel_config=cfg, memory_max_slots=0)
    old = install(a, ExprNode("var", "x"))
    new = install(a, ExprNode("var", "z"), status="shadow")
    return a, old, new


def feed(a, y):
    return a.settle(a.predict([2., 4.]), y, allow_edits=False)


class TestCapacityReview(unittest.TestCase):
    def test_reversal_in_fresh_window_cannot_earn_credit(self):
        a, old, new = trial(enable_long_credit=True, enable_fair_review=True)
        for _ in range(3):
            result = feed(a, 4.)
            self.assertFalse(result["edit_outcomes"])
            self.assertFalse(result["promoted"])
        self.assertEqual(new.shadow_trials, 0)
        self.assertEqual(len(a.graph.shadow_nodes()), 1)
        self.assertEqual(a.long_credit.summary()["promoted"], 0)
        self.assertFalse(feed(a, {})["formal_errs"])
        for _ in range(3):
            result = feed(a, 2.)
        self.assertEqual(result["rejected"], [new.node_id])
        self.assertEqual(len(result["long_credit_records"]), 1)
        self.assertLess(result["long_credit_records"][0][-1], 0.)
        self.assertFalse(a.kernel.capacity_review.pending)
        self.assertFalse(a.kernel.fair_review.pending)
        self.assertEqual(a.preview([2., 4.]).chosen_nodes["y"], old.node_id)

    def test_pre_window_delayed_label_cannot_join_even_when_version_is_unchanged(self):
        a, old, new = trial()
        delayed = a.kernel.defer(a.predict([2., 4.]))
        for _ in range(3):
            feed(a, 4.)
        frame = a.kernel.resume_delayed(delayed)
        self.assertNotIn(new.node_id, frame.shadow_preds["y"])
        a.settle(frame, 4., allow_edits=False)
        self.assertEqual(new.shadow_trials, 0)
        for _ in range(3):
            result = feed(a, 4.)
        self.assertEqual(result["promoted"], [new.node_id])
        self.assertEqual(result["demoted"], [old.node_id])
        self.assertEqual(a.kernel.capacity_review.stats["exchanged"], 1)
        self.assertEqual(len(a.graph.active_nodes()), 1)

    def test_full_chain_cannot_evict_own_ancestor_without_packing(self):
        cfg = UnifiedKernelConfig(max_active_per_port=1, min_shadow_trials=3,
                                  enable_capacity_shadow=True)
        a = UnifiedSelfGrowingAgent(["x"], kernel_config=cfg)
        old = install(a, ExprNode("var", "x"))
        new = install(a, ExprNode("call", "sq", (ExprNode("var", old.node_id),)), status="shadow")
        for _ in range(6):
            result = a.settle(a.predict([2.]), 4., allow_edits=False)
        self.assertEqual(result["rejected"], [new.node_id])
        self.assertEqual(result["demoted"], [])
        self.assertTrue(old.is_active)
        self.assertEqual(a.kernel.capacity_review.stats["no_safe_exchange"], 1)

    def test_changed_incumbent_cannot_inherit_paired_evidence(self):
        a, old, new = trial()
        for _ in range(5):
            feed(a, 4.)
        old.created_step += 1
        result = feed(a, 4.)
        self.assertEqual(result["rejected"], [new.node_id])
        self.assertTrue(old.is_active)
        self.assertFalse(a.kernel.capacity_review.pending)

    def test_other_port_cannot_be_displaced_on_unrelated_evidence(self):
        cfg = UnifiedKernelConfig(max_active_nodes=1, min_shadow_trials=3,
                                  enable_capacity_shadow=True)
        a = UnifiedSelfGrowingAgent(["x", "z"], ["primary", "other"], kernel_config=cfg)
        old = install(a, ExprNode("var", "x"), port="primary")
        new = install(a, ExprNode("var", "z"), port="other", status="shadow")
        for x in (4., -4.) * 3:
            result = a.settle(a.predict([2., x]), {"other": x}, allow_edits=False)
        self.assertEqual(result["rejected"], [new.node_id])
        self.assertTrue(old.is_active)
        self.assertEqual(a.kernel.capacity_review.stats["no_safe_exchange"], 1)

    def test_existing_shadow_evidence_can_already_buy_a_slot(self):
        a, old, new = trial()
        a.kernel.use_shadow_evidence = True
        for _ in range(3):
            result = feed(a, 4.)
        self.assertEqual(result["promoted"], [new.node_id])
        self.assertEqual(result["demoted"], [old.node_id])
        self.assertEqual(a.kernel.capacity_review.stats["ordinary"], 1)
        self.assertFalse(a.kernel.capacity_review.pending)

    def test_waking_ancestors_count_against_capacity_before_promotion(self):
        a, old, new = trial()
        old.status = "dormant"
        # The port looks empty but restoring one upstream plus the new
        # computation would consume two slots.
        child = install(a, ExprNode("call", "sq", (ExprNode("var", old.node_id),)), status="shadow")
        self.assertTrue(a.kernel.capacity_review._pressure(a.kernel, child))
        self.assertFalse(a.kernel.capacity_review._pressure(a.kernel, new))

    def test_inherited_abstention_gets_a_local_trial_without_credit_for_rest(self):
        a = UnifiedSelfGrowingAgent(["x"], enable_self_meta=True,
                                    kernel_config=UnifiedKernelConfig(enable_long_credit=True))
        ctrl = a.plasticity_ctrl
        ctrl.rng = Mock()
        ctrl.rng.random.return_value = .3
        obs = ctrl.monitors["y"].observe()
        with patch.object(ctrl.meta, "start_window", return_value=-1.), \
                patch.object(ctrl.meta, "decision_rule", return_value="old"):
            self.assertGreater(ctrl._next_plasticity("y", obs), 0.)
            self.assertTrue(ctrl._win_is_probe["y"])
            self.assertFalse(a.long_credit.tested_ports)
            a.long_credit.tested_ports.add("y")
            self.assertEqual(ctrl._next_plasticity("y", obs), 0.)
            self.assertEqual(ctrl.meta.settled_count, 0)
