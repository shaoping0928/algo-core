"""A structural match can represent different executable predictions."""
import copy
import math
import unittest

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing import BoundExpression, ExprNode, GrowthConfig, SelfGrowingRuntime, UnifiedNodeStore
from core.self_growing.program import RuleProgram


def binding(i, expr, **kwargs):
    return BoundExpression(str(i), expr, FactRef("versions", i).op("study", 0), **kwargs)


class TestCalibrationVersions(unittest.TestCase):
    def test_refit_earns_its_own_promotion_then_original_returns(self):
        rt = SelfGrowingRuntime(("a", "b"), growth_config=GrowthConfig(calibrate_linear=True))
        data = np.random.default_rng(13).normal(size=(288, 2))
        winners = []
        for rows, coefficient in zip(np.split(data, 3), (1., -2., 1.)):
            errors = []
            for a, b in rows:
                receipt = rt.predict([a, b])
                report = rt.settle(receipt, coefficient * a * a)
                errors.append(report["formal_err"])
                installed = report["processor"].get("installed")
                if installed and installed not in receipt.shadow_preds:
                    new = rt.bound_exprs[installed]
                    self.assertEqual((new.status, new.shadow_trials, new.live_uses), ("shadow", 0, 0))
                    self.assertFalse(new.shadow_verified)
                    if winners:
                        self.assertEqual(winners[0].status, "archived")
                        self.assertTrue(winners[0].shadow_verified)
            self.assertLess(np.mean(errors[-64:]), 1e-10)
            winner = rt.bound_exprs[receipt.chosen_expr_id]
            self.assertTrue(winner.shadow_verified)
            self.assertGreaterEqual(winner.shadow_trials, rt.kernel.config.min_shadow_trials)
            self.assertAlmostEqual(winner.scale, coefficient)
            self.assertEqual(receipt.origin_ref, winner.origin_ref)
            winners.append(winner)

        original, refit, recalled = winners
        self.assertEqual(original.expr.canonical_key(), refit.expr.canonical_key())
        self.assertNotEqual(original.origin_ref, refit.origin_ref)
        self.assertIs(recalled, original)
        self.assertEqual(len(rt.bound_exprs), 2)
        gates = {r.target: r.parents for r in rt.kernel.ledger.records.values() if r.kind == "promote_expr"}
        self.assertEqual(gates, {rule.expr_id: (rule.origin_ref,) for rule in (original, refit)})

    def test_roundoff_reuses_evidence_but_changed_bias_gets_a_new_trial(self):
        store = UnifiedNodeStore(("a", "b"))
        a, b = ExprNode("var", "a"), ExprNode("var", "b")
        expr, swapped = ExprNode("call", "add", (a, b)), ExprNode("call", "add", (b, a))
        old = binding(1, expr, scale=2., shadow_trials=3)
        store.register_bound_expr(old)
        near = binding(2, swapped, scale=math.nextafter(2., 3.), bias=1e-15)
        self.assertEqual(store.register_bound_expr(near), (old, False))
        refit = binding(2, swapped, scale=2., bias=0.5)
        self.assertEqual(store.register_bound_expr(refit), (refit, True))
        self.assertEqual(store.register_bound_expr(binding(3, expr, scale=2., bias=0.5)), (refit, False))
        self.assertEqual((old.shadow_trials, old.bias, refit.shadow_trials), (3, 0., 0))
        with self.assertRaises(ValueError):
            store.register_bound_expr(binding(1, expr, scale=-2.))
        self.assertIs(store.bound_exprs[old.expr_id], old)

    def test_noisy_refits_are_bounded_and_preserve_verified_and_active_rules(self):
        store = UnifiedNodeStore(("x",), max_active_exprs=1)
        x = ExprNode("var", "x")
        failed = binding(0, x, status="archived")
        active = binding(1, x, scale=-1., status="active", shadow_verified=True)
        archive = binding(2, x, scale=2., status="archived", shadow_verified=True)
        for rule in (failed, active, archive):
            store.register_bound_expr(rule)
        for i in range(3, 303):
            store.register_bound_expr(binding(i, x, bias=i * 1e-7))
            self.assertLessEqual(len(store.bound_exprs), 3)
        self.assertEqual(store.active_exprs(), {active.expr_id: active})
        self.assertEqual(store.archived_exprs(), {archive.expr_id: archive})
        self.assertEqual(store.register_bound_expr(binding(303, x, scale=-1.)), (active, False))
        self.assertTrue(store.register_bound_expr(binding(303, x))[1])

    def test_legacy_single_binding_checkpoint_accepts_refits(self):
        store = UnifiedNodeStore(("x",))
        x = ExprNode("var", "x")
        old = binding(1, x)
        store.register_bound_expr(old)
        del store._other_calibrations
        restored = copy.deepcopy(store)
        self.assertEqual(restored.register_bound_expr(binding(2, x)), (old, False))
        self.assertTrue(restored.register_bound_expr(binding(2, x, scale=3.))[1])
        self.assertEqual(restored._expr_canonical[x.canonical_key()], old.expr_id)

    def test_reproposal_restarts_validation_without_old_scoring_history(self):
        store = UnifiedNodeStore(("x",))
        x = ExprNode("var", "x")
        old = binding(1, x, status="archived", shadow_verified=True, shadow_trials=5,
                      live_uses=13, live_mae_gain_sum=7., recent_err_ema=9.)
        store.register_bound_expr(old)
        rule, created = store.register_bound_expr(binding(2, x))
        self.assertFalse(created)
        self.assertIs(rule, old)
        self.assertEqual((rule.status, rule.shadow_verified, rule.shadow_trials), ("shadow", False, 0))
        self.assertEqual((rule.live_uses, rule.live_mae_gain_sum, rule.recent_err_ema), (0, 0., 0.))

    def test_optional_node_requires_every_row_for_study_and_archive_replay(self):
        store = UnifiedNodeStore(("x",))
        old = binding(1, ExprNode("var", "prior"), status="archived", shadow_verified=True)
        store.register_bound_expr(old)
        for i in range(4):
            nodes = {"x": -1.}
            if i:
                nodes["prior"] = float(i)
            store.commit_short_term(i, nodes, actual_y=float(i), baseline_pred=-1., formal_err=1.+i)
        self.assertNotIn("prior", store.recent_batch(4, extra_inputs=("prior",))[0])
        self.assertEqual(store.wake_matching_archived_exprs({}, window=4), [])
        self.assertEqual(old.status, "archived")
        mat, y, _ = store.recent_batch(3, extra_inputs=("prior",))
        np.testing.assert_array_equal(mat["prior"], y)
        self.assertEqual(store.wake_matching_archived_exprs({}, window=3), [old.expr_id])

    def test_program_key_is_separate_and_archive_scan_skips_stateful_code(self):
        rt = SelfGrowingRuntime(("x",))
        for x in (1., 2., 3.):
            rt.settle(rt.predict([x]), x)
        expr = ExprNode("var", "x")
        rule = binding(1, RuleProgram.compile(expr), lifted_parents=("unused",))
        self.assertTrue(rt.store.register_bound_expr(rule)[1])
        self.assertEqual(rule.lifted_parents, ())
        self.assertEqual(list(rt.store._protected_roots()), [])
        self.assertEqual(rt.store.register_bound_expr(binding(2, RuleProgram.compile(expr))), (rule, False))
        self.assertTrue(rt.store.register_bound_expr(binding(2, expr))[1])
        rule.status = "archived"
        self.assertEqual(rt.store.wake_matching_archived_exprs(rt.atomics), [])
        self.assertEqual(rule.status, "archived")
