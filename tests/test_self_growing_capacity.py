"""F5 applies to a full batch of proposals and promotions, including protected rules."""
import unittest

from core.self_growing import (
    BoundExpression,
    ConditionalBoundExpression,
    ExprNode,
    GrowthConfig,
    KernelConfig,
    ManagedSymbolicRule,
    MetaStrategyRuntime,
    SelfGrowingRuntime,
    SymbolicConfig,
    SymbolicPointerRule,
    SymbolicSelfGrowingRuntime,
    UnifiedHybridRuntime,
)


class TestSelfGrowingCapacity(unittest.TestCase):
    context = ("A", "B", "C", "D", "TAG", "KEY")

    def test_symbolic_shadow_capacity_includes_new_proposals(self):
        rt = SymbolicSelfGrowingRuntime(SymbolicConfig(max_shadow_rules=2))
        receipt = rt.predict(self.context, (self.context + ("V",),))
        study = rt.settle(receipt, "V")["processor"]
        self.assertGreater(study["proposed"], 2)
        self.assertEqual(len(rt.rules), 2)
        self.assertEqual(set(study["added"]), set(rt.rules))
        self.assertEqual(set(rt._rule_to_id.values()), set(rt.rules))

    def test_symbolic_simultaneous_promotions_report_only_retained_rules(self):
        cfg = SymbolicConfig(max_active_rules=1, max_archived_rules=2)
        rt = SymbolicSelfGrowingRuntime(cfg)
        for i in range(cfg.min_shadow_trials + 1):
            answer = f"V{i}"
            # The last baseline hits, so no study or wake can mask the promotion decision.
            baseline = answer if i == cfg.min_shadow_trials else None
            receipt = rt.predict(self.context, (self.context + (answer,),), baseline=baseline)
            report = rt.settle(receipt, answer)
        self.assertGreater(len(receipt.shadow_preds), 1)
        self.assertEqual(len(rt.active_rules()), 1)
        self.assertEqual(report["promoted"], list(rt.active_rules()))
        self.assertEqual(set(report["demoted"]), set(receipt.shadow_preds) - set(rt.active_rules()))
        self.assertEqual(len(rt.archived_rules()), 2)

    def test_repeated_studies_preserve_shadow_evidence_and_capacity_decision(self):
        rt = SymbolicSelfGrowingRuntime(SymbolicConfig(max_active_rules=1, max_shadow_rules=2))
        for i in range(10):
            answer = f"V{i}"
            receipt = rt.predict(self.context, (self.context + (answer,),), baseline="WRONG")
            report = rt.settle(receipt, answer)
            self.assertLessEqual(len(rt.active_rules()), 1)
            self.assertLessEqual(sum(r.status == "shadow" for r in rt.rules.values()), 2)
            if i == rt.cfg.min_shadow_trials:
                self.assertEqual(len(report["promoted"]), 1)
                self.assertEqual(report["promoted"], list(rt.active_rules()))
                self.assertFalse(report["processor"].get("woken"))
        self.assertEqual(len(rt.active_rules()), 1)

    def test_symbolic_archive_limit_on_failed_trials_without_promotion(self):
        rt = SymbolicSelfGrowingRuntime(SymbolicConfig(max_archived_rules=1, min_shadow_trials=1))
        records = (self.context + ("V",),)
        rt.settle(rt.predict(self.context, records), "V")
        report = rt.settle(rt.predict(self.context, records, baseline="other"), "other")
        self.assertGreater(len(report["demoted"]), 1)
        self.assertFalse(report["promoted"])
        self.assertEqual(len(rt.archived_rules()), 1)

    def test_numeric_batch_promotes_only_best_and_records_one_gate_event(self):
        cfg = KernelConfig(max_active_exprs=1, min_shadow_trials=1)
        rt = SelfGrowingRuntime(["x", "y"], kernel_config=cfg)
        origin = rt.kernel.ledger.record(0, "study", "study", is_growth_origin=True).ref
        for name in ("x", "y"):
            rt.store.register_bound_expr(BoundExpression(name, ExprNode("var", name), origin))
        report = rt.settle(rt.predict([4.0, 3.0]), 4.0)
        self.assertEqual(list(rt.store.active_exprs()), ["x"])
        self.assertEqual(report["promoted"], ["x"])
        self.assertEqual(report["demoted"], ["y"])
        gates = [r.target for r in rt.kernel.ledger.records.values() if r.kind == "promote_expr"]
        self.assertEqual(gates, ["x"])

    def test_numeric_wake_cannot_reverse_a_capacity_decision_on_the_same_fact(self):
        cfg = KernelConfig(max_active_exprs=1, min_shadow_trials=3)
        for runtime in (SelfGrowingRuntime, MetaStrategyRuntime):
            with self.subTest(runtime=runtime.__name__):
                rt = runtime(["x", "z"], kernel_config=cfg)
                origin = rt.kernel.ledger.record(0, "study", "study").ref
                for name in ("x", "z"):
                    rt.store.register_bound_expr(BoundExpression(name, ExprNode("var", name), origin))
                for x in (1., -2., 5.):
                    report = rt.settle(rt.predict([x, 0.9 * x]), x)
                self.assertEqual(report["promoted"], ["x"])
                self.assertEqual(report["demoted"], ["z"])
                self.assertEqual(report["capacity_demoted"], ["z"])
                self.assertEqual(list(rt.store.active_exprs()), ["x"])
                self.assertEqual(rt.store.expr_wakeups, 0)

    def test_archive_wake_scores_calibrated_prediction(self):
        rt = SelfGrowingRuntime(["x"])
        for value in (1.0, 2.0, 3.0):
            rt.settle(rt.predict([value]), value)
        origin = rt.kernel.ledger.record(2, "study", "study", is_growth_origin=True).ref
        rule = BoundExpression("x", ExprNode("var", "x"), origin, scale=3.0, bias=2.0, status="archived")
        rt.store.register_bound_expr(rule)
        self.assertEqual(rt.store.wake_matching_archived_exprs(rt.atomics), [])
        self.assertEqual(rule.status, "archived")
        self.assertEqual(rt.store.expr_wakeups, 0)

    def test_archive_match_retries_failed_rule_but_recalls_verified_rule_immediately(self):
        rt = SelfGrowingRuntime(["x"], kernel_config=KernelConfig(min_shadow_trials=2),
                                growth_config=GrowthConfig(enable_archive_wake=False))
        origin = rt.kernel.ledger.record(0, "study", "study").ref
        rule = BoundExpression("x", ExprNode("var", "x"), origin)
        rt.store.register_bound_expr(rule)
        for x in (10., -10.):
            rt.settle(rt.predict([x]), 0.)
        self.assertEqual(rule.status, "archived")
        for x in (1., -2., 5.):
            rt.settle(rt.predict([x]), x)
        self.assertEqual(rt.store.wake_matching_archived_exprs(rt.atomics, window=3), [])
        self.assertEqual((rule.status, rule.shadow_trials), ("shadow", 0))
        for x in (-4., 6.):
            receipt = rt.predict([x])
            self.assertIsNone(receipt.chosen_expr_id)
            rt.settle(receipt, x)
        self.assertEqual(rule.status, "active")
        rule.status = "archived"
        self.assertEqual(rt.store.wake_matching_archived_exprs(rt.atomics, window=3), ["x"])
        self.assertEqual(rule.status, "active")

    def test_symbolic_archive_match_cannot_bypass_failed_shadow_trials(self):
        rt = SymbolicSelfGrowingRuntime()
        origin = rt.ledger.record(0, "study", "study").ref
        pointer = SymbolicPointerRule(-1, 1)
        rule = ManagedSymbolicRule("failed", pointer, origin, status="archived", shadow_trials=4)
        rt.rules[rule.rule_id] = rule
        rt._rule_to_id[pointer] = rule.rule_id
        rt._short_term = [(("key",), (("key", v),), v, None) for v in range(3)]
        detail, net, _ = rt._exec_wake_archive(3, rt.archived_rules())
        self.assertEqual(detail["woken"], [])
        self.assertLessEqual(net, 0.)
        self.assertEqual((rule.status, rule.shadow_trials), ("shadow", 0))
        self.assertFalse(rt.active_rules())

    def test_hybrid_batch_uses_same_active_limit_as_numeric_expressions(self):
        cfg = KernelConfig(max_active_exprs=1, min_shadow_trials=1)
        rt = UnifiedHybridRuntime(["x", "y"], kernel_config=cfg)
        origin = rt.kernel.ledger.record(0, "study", "hybrid_study", is_growth_origin=True).ref
        for name in ("x", "y"):
            rt.hybrid_rules[name] = ConditionalBoundExpression(
                name, "mode", "A", ExprNode("var", name), ExprNode("const", 0.0), origin
            )
        report = rt.settle(rt.predict([4.0, 3.0], {"mode": "A"}), 4.0)
        self.assertEqual(list(rt.active_hybrid_rules()), ["x"])
        self.assertEqual(report["promoted"], ["x"])
        self.assertEqual(report["demoted"], ["y"])
        self.assertEqual(rt.hybrid_rules["y"].status, "archived")
