"""A change to the judge requires forecasts, paired futures and independent evidence."""
from dataclasses import replace
import unittest

from core.self_growing import (ExprNode, GrowthConfig, KernelConfig, RetentionPolicy,
                               RuleProgram, SelfGrowingRuntime, Tape, instruction)


def step(rt, x, y):
    return rt.settle(rt.predict([0.], context={"z": x}), y)


def prefix(policy=None, *, limit=6):
    rt = SelfGrowingRuntime(
        ("x",), context_names=("z",), retention=policy,
        kernel_config=KernelConfig(min_shadow_trials=2, max_active_exprs=limit),
        growth_config=GrowthConfig(min_facts_to_study=999, enable_archive_wake=False))
    rt.propose_program(RuleProgram.compile(ExprNode("var", "z")))
    for x in (1., -1.) * 3:
        step(rt, x, x)
    return rt


def finish(rt, useful):
    for x in (2., -2., 2.):
        out = step(rt, x, x if useful else 0.)
    return out["retention_feedback"]


def learned():
    policy = RetentionPolicy(horizon=3, window=2)
    for i in range(6):
        rt = prefix(policy)
        step(rt, 2., .9 if i % 2 else 0.)
        finish(rt, not i % 2)
        policy = rt.retention.fork()
    return policy


class RetentionTests(unittest.TestCase):
    def test_invalid_limits(self):
        for kwargs in (dict(mode="other"), dict(horizon=0), dict(horizon=1.2),
                       dict(price=-1), dict(price=float("nan")), dict(capacity=1, window=2)):
            with self.assertRaises(ValueError):
                RetentionPolicy(**kwargs)

    def test_two_pre_fact_receipts_and_single_feedback(self):
        rt = prefix(RetentionPolicy(horizon=3, window=2))
        self.assertIsNone(rt.retention.pending)
        info = step(rt, 2., 0.)
        pair = rt.retention.pending
        self.assertFalse(info["retention"]["initial"])
        self.assertEqual(info["demoted"], ["E0001"])
        self.assertNotIn("retention_feedback", info)
        self.assertIsNot(pair.other.store, rt.store)
        self.assertIsNot(pair.other.kernel.ledger, rt.kernel.ledger)
        private = pair.other.kernel.ledger.records[pair.origin]
        self.assertEqual((private.status, private.kind), ("shadow", "retain"))
        self.assertEqual(rt.kernel.ledger.records[pair.origin].kind, "archive")
        self.assertIsNone(pair.other.retention)
        self.assertIn("E0001", pair.other.store.active_exprs())
        for x in (2., -2.):
            receipt = rt.predict([0.], context={"z": x})
            self.assertEqual(pair.forecast.formal_pred, x)
            self.assertEqual(receipt.chosen_source, "v2_ridge")
            self.assertEqual(receipt.formal_pred, receipt.baseline_pred)
            self.assertIsNot(receipt, pair.forecast)
            with self.assertRaises(RuntimeError):
                rt.settle(replace(receipt), x)
            with self.assertRaises(ValueError):
                rt.settle(receipt, float("nan"))
            self.assertIsNotNone(pair.forecast)
            self.assertNotIn("retention_feedback", rt.settle(receipt, x))
            self.assertEqual(rt.retention.gate.count, 0)
            self.assertIsNone(rt.retention.fork().pending)
        receipt = rt.predict([0.], context={"z": 2.})
        result = rt.settle(receipt, 2.)["retention_feedback"]
        with self.assertRaises(RuntimeError):
            rt.settle(receipt, 2.)
        self.assertIsNone(rt.retention.pending)
        self.assertEqual((rt.retention.gate.count, rt.retention.value.count), (1, 1))
        self.assertEqual((result["start"], result["end"]), (6, 9))
        self.assertEqual((result["keep_error"], result["archive_error"]), (0., 6.))
        self.assertAlmostEqual(result["keep_cost"], rt.retention.shadow_cost)
        self.assertAlmostEqual(result["gain"], 6. - result["keep_cost"])
        self.assertEqual(result["residual"], result["gain"] - info["retention"]["expected"])
        ledger = rt.kernel.ledger
        record = ledger.records[pair.origin]
        self.assertEqual(record.parents, (rt.bound_exprs["E0001"].origin_ref,))
        last = ledger.records[ledger.ordered_refs[-1]]
        self.assertEqual(last.parents, (record.ref,))
        self.assertEqual(last.details, result)
        self.assertNotIn(record.ref, ledger.growth_stats)
        self.assertEqual(rt.kernel.fact_clock, 10)

    def test_shadow_preserves_actions_and_does_not_peek(self):
        a, b = (prefix(RetentionPolicy(horizon=3)) for _ in range(2))
        initial = step(a, 2., 0.)["retention"]
        self.assertEqual(initial, step(b, 2., 0.)["retention"])
        self.assertGreater(finish(a, True)["gain"], 0.)
        self.assertLess(finish(b, False)["gain"], 0.)
        baseline = prefix()
        for x, y in ((2., 0.), (2., 2.), (-2., -2.), (2., 2.)):
            step(baseline, x, y)
        self.assertEqual(baseline.store.short_term, a.store.short_term)
        self.assertEqual(baseline.processor.dispatch_counts, a.processor.dispatch_counts)
        self.assertEqual(baseline.kernel.total_cost_spent, a.kernel.total_cost_spent)

    def test_external_change_invalidates_an_unfinished_pair(self):
        rt = prefix(RetentionPolicy(horizon=3))
        step(rt, 2., 0.)
        step(rt, 2., 2.)
        pair = rt.retention.pending
        rt.propose_program(RuleProgram.compile(ExprNode("var", "x")))
        self.assertIsNone(rt.retention.pending)
        self.assertEqual(rt.retention.gate.count, 0)
        cancelled, = (r for r in rt.kernel.ledger.records.values() if r.kind == "cancel_retention")
        self.assertEqual(cancelled.parents, (pair.origin,))

    def test_both_directions_require_two_future_blocks(self):
        policy = RetentionPolicy(horizon=3, window=2)
        for i in range(6):
            rt = prefix(policy)
            decision = step(rt, 2., .9 if i % 2 else 0.)["retention"]
            self.assertIsNone(decision["rule"])
            if i >= 2:
                self.assertNotEqual(decision["initial"], decision["trial"])
            self.assertEqual(decision["initial"], decision["executed"])
            finish(rt, not i % 2)
            policy = rt.retention
        self.assertEqual([(e["step"], e["action"]) for e in policy.gate.events],
                         [(2, "proposed"), (6, "promoted")])
        for label, keep in ((0., True), (.9, False)):
            for mode in ("shadow", "active", "frozen"):
                rt = prefix(policy.fork(mode=mode))
                report = step(rt, 2., label)
                d = report["retention"]
                self.assertEqual((d["initial"], d["suggested"]), (not keep, keep))
                self.assertEqual(d["executed"], keep if mode != "shadow" else not keep)
                self.assertEqual("E0001" in rt.store.active_exprs(), d["executed"])
                self.assertEqual(d["final_status"] == "active", d["executed"])
                self.assertEqual(rt.retention.pending is None, mode == "frozen")
                if mode == "active":
                    self.assertEqual(rt.retention.pending.other.retention.mode, "frozen")
                    self.assertEqual(finish(rt, keep)["gain"] > 0, keep)
                    self.assertEqual(rt.retention.gate.count, 7)
        self.assertEqual(policy.gate.count, 6)

    def test_negative_feedback_can_withdraw_a_promoted_judgement(self):
        rt = prefix(learned().fork(mode="active"))
        decision = step(rt, 2., 0.)["retention"]
        self.assertTrue(decision["executed"])
        self.assertLess(finish(rt, False)["gain"], 0.)
        self.assertIsNotNone(rt.retention.gate.active)
        rt = prefix(rt.retention)
        self.assertTrue(step(rt, 2., 0.)["retention"]["executed"])
        self.assertLess(finish(rt, False)["gain"], 0.)
        self.assertIsNone(rt.retention.gate.active)
        self.assertIn("retired", [e["action"] for e in rt.retention.gate.events])

    def test_capacity_eviction_has_no_vote(self):
        rt = prefix(learned().fork(mode="active"), limit=1)
        rt.propose_program(RuleProgram.compile(ExprNode("call", "neg", (ExprNode("var", "z"),))))
        step(rt, 1., -.9)
        result = step(rt, 2., -2.)
        self.assertIn("E0001", result["capacity_demoted"])
        self.assertNotIn("retention", result)
        self.assertNotIn("E0001", rt.store.active_exprs())

    def test_fault_cannot_be_overridden(self):
        rt = prefix(learned().fork(mode="active"))
        be = rt.bound_exprs["E0001"]
        tape = Tape.assemble([0, 0, 0, 0], [
            instruction("copy", 4, 2), instruction("copy", 2, 5, when=5)])
        be.expr = RuleProgram(tape, (("z", 2), ("feedback.actual", 5)), 4, 1)
        be.image = None
        result = step(rt, 2., .1)
        self.assertIn("E0001", result["execution"]["failed"])
        self.assertNotIn("retention", result)
        self.assertEqual(be.status, "archived")
        self.assertFalse(be.shadow_verified)


if __name__ == "__main__":
    unittest.main()
