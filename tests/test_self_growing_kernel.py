"""Unit tests for core/self_growing: Immutable Kernel (F1-F5), v2 NodeBank/Ridge bridge,
LiftedOperator rebinding, deduplicated Royalty Credit, and Homeostasis archival/wake-up."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing import (
    ExprNode,
    GrowthConfig,
    HomeostasisPool,
    ImmutableKernel,
    KernelConfig,
    ProvenanceLedger,
    SelfGrowingRuntime,
    lift_expression,
)


class TestSelfGrowingKernel(unittest.TestCase):
    def test_f1_causal_freeze_prevents_double_settle_and_unsettled_step(self) -> None:
        rt = SelfGrowingRuntime(["x0", "x1"], growth_config=GrowthConfig(min_facts_to_study=100))
        r1 = rt.predict({"x0": 1.0, "x1": 2.0})
        # Attempting a second predict before settling r1 violates F1
        with self.assertRaises(RuntimeError):
            rt.predict({"x0": 3.0, "x1": 4.0})
        rt.settle(r1, 3.0)
        # Double-settling r1 violates F1
        with self.assertRaises(RuntimeError):
            rt.settle(r1, 3.0)

    def test_f3_royalty_credit_deduplicates_diamond_ancestors(self) -> None:
        ledger = ProvenanceLedger(stream="test", royalty_decay=0.8, royalty_share=0.5)
        origin = ledger.record(0, "study", "study", cost=0.10, is_growth_origin=True)
        # Diamond dependency: lift_a & lift_b both descend from origin; use descends from both
        lift_a = ledger.record(1, "lift", "lift_operator", parents=(origin.ref,), cost=0.05, is_growth_origin=True)
        lift_b = ledger.record(2, "lift", "lift_operator", parents=(origin.ref,), cost=0.05, is_growth_origin=True)
        use = ledger.record(3, "exec", "apply_expr", parents=(lift_a.ref, lift_b.ref), cost=0.01)

        fact = FactRef("test", 3)
        credited = ledger.credit_royalty(use.ref, fact, net_gain=2.0)
        # Origin must be credited AT MOST ONCE for fact 3 despite two paths!
        self.assertEqual(ledger.growth_stats[origin.ref].unique_facts_credited, 1)
        self.assertEqual(ledger.growth_stats[lift_a.ref].unique_facts_credited, 1)
        self.assertEqual(ledger.growth_stats[lift_b.ref].unique_facts_credited, 1)
        self.assertEqual(len(credited), 3)
        # Re-crediting the exact same fact is a strict no-op
        self.assertEqual(ledger.credit_royalty(use.ref, fact, net_gain=2.0), [])

    def test_f5_homeostasis_enforces_active_cap_and_wakes_zero_ce_archive(self) -> None:
        ledger = ProvenanceLedger(stream="test")
        pool = HomeostasisPool(max_active_ops=2, max_archived_ops=8)
        ops = []
        for i, (op1, op2) in enumerate((("add", "mul"), ("sub", "mul"), ("add", "sq"))):
            origin = ledger.record(i, "lift", "lift_operator", cost=0.05, is_growth_origin=True)
            if op2 == "sq":
                expr = ExprNode("call", "add", (ExprNode("call", "sq", (ExprNode("var", "x0"),)), ExprNode("var", "x1")))
            else:
                expr = ExprNode("call", op1, (ExprNode("call", op2, (ExprNode("var", "x0"), ExprNode("var", "x1"))), ExprNode("var", "x2")))
            lop = lift_expression(expr, f"OP{i+1:03d}", origin.ref, mdl_gain=float(i + 1), newborn_trials=0)
            self.assertIsNotNone(lop)
            lop.live_net_gain = float(i + 1)
            pool.register_shadow(lop)
            pool.promote(lop.op_id)
            ops.append(lop)

        # Active cap = 2: lowest-utility OP001 must be demoted to archive, NOT deleted!
        self.assertEqual(len(pool.active_operators()), 2)
        self.assertIn("OP001", pool.archived_operators())
        self.assertEqual(pool.demotions, 1)

        # Waking OP001 restores it to active and demotes next lowest while preserving cap=2
        self.assertTrue(pool.wake_archived("OP001"))
        self.assertEqual(len(pool.active_operators()), 2)
        self.assertIn("OP001", pool.active_operators())
        self.assertEqual(pool.wakeups, 1)

    def test_lift_expression_rebinds_zero_shot_to_unseen_columns(self) -> None:
        ledger = ProvenanceLedger(stream="test")
        origin = ledger.record(0, "lift", "lift_operator", cost=0.05, is_growth_origin=True)
        # Concrete expression over x0, x1, x2: (x0 * x1) + x2
        concrete = ExprNode(
            "call",
            "add",
            (ExprNode("call", "mul", (ExprNode("var", "x0"), ExprNode("var", "x1"))), ExprNode("var", "x2")),
        )
        lop = lift_expression(concrete, "OP001", origin.ref)
        self.assertIsNotNone(lop)
        self.assertEqual(lop.arity, 3)

        # Rebind OP001 onto brand-new columns x5, x6, x7 inside a composite mul(OP001(x5, x6, x7), x8)!
        composed = ExprNode(
            "call",
            "mul",
            (
                ExprNode("call", "OP001", (ExprNode("var", "x5"), ExprNode("var", "x6"), ExprNode("var", "x7"))),
                ExprNode("var", "x8"),
            ),
        )
        env = {"x5": 2.0, "x6": 3.0, "x7": 4.0, "x8": 5.0}
        val = composed.eval_dict(env, lifted_ops={"OP001": lop})
        self.assertAlmostEqual(val, (2.0 * 3.0 + 4.0) * 5.0, places=6)

    def test_v2_nodebank_and_ridge_baseline_wired_live(self) -> None:
        rt = SelfGrowingRuntime(["x0", "x1", "x2"], growth_config=GrowthConfig(min_facts_to_study=200))
        rng = np.random.default_rng(7)
        errs = []
        for _ in range(35):
            x = rng.normal(size=3)
            y = float(2.0 * x[0] - 1.5 * x[1] + 0.5 * x[2])
            rec = rt.predict({"x0": x[0], "x1": x[1], "x2": x[2]})
            rep = rt.settle(rec, y)
            errs.append(rep["baseline_err"])
        # v2 RidgeWorldModel should learn exact linear map after fitting!
        self.assertTrue(rt.kernel._v2_fitted)
        self.assertLess(float(np.mean(errs[-10:])), 0.05)

    def test_experience_processor_learns_to_stop_on_negative_value_and_routes_royalty(self) -> None:
        from core.self_growing import ExperienceProcessor, INSTR_NOOP, INSTR_STUDY

        ledger = ProvenanceLedger(stream="proc_test")
        proc = ExperienceProcessor(min_ctx_trials=2)
        ctx_bad = (True, False, True)
        # Try STUDY twice with negative immediate cost and 0 royalty -> processor switches to NOOP_STOP!
        for i in range(2):
            chosen = proc.choose(ctx_bad, [INSTR_NOOP, INSTR_STUDY])
            self.assertEqual(chosen, INSTR_STUDY)
            rec = ledger.record(i, "study", "study", cost=0.30, is_growth_origin=True)
            proc.record_execution(ctx_bad, INSTR_STUDY, -0.30, origin_ref=rec.ref)
        self.assertEqual(proc.choose(ctx_bad, [INSTR_NOOP, INSTR_STUDY]), INSTR_NOOP)

        # Now apply cross-round positive royalty to that origin -> STUDY flips back to positive value!
        proc.apply_royalties([(rec.ref, 1.50)])
        self.assertEqual(proc.choose(ctx_bad, [INSTR_NOOP, INSTR_STUDY]), INSTR_STUDY)


if __name__ == "__main__":
    unittest.main()
