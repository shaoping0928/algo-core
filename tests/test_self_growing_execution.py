"""Integration invariants across discovery, shadow, formal execution and recall."""
from dataclasses import replace
from math import fsum
import unittest

import numpy as np

from core.self_growing import (BoundExpression, ExprNode, GrowthConfig, KernelConfig, RuleProgram,
                              SelfGrowingRuntime, Tape, instruction)
from probes.self_growing.instruction_reuse import audit
from probes.self_growing.unified_execution import audit as execution_audit


def runtime(trials=1, **options):
    return SelfGrowingRuntime(
        ("x",), kernel_config=KernelConfig(min_shadow_trials=trials, **options),
        growth_config=GrowthConfig(min_facts_to_study=1000, enable_archive_wake=False))


def accumulator():
    # Predict x + the previous outcome, then store the revealed outcome.
    tape = Tape.assemble([0, 0, 0, 0], [instruction("add", 4, 2, 3), instruction("copy", 3, 5)])
    return RuleProgram(tape, (("x", 2), ("feedback.actual", 5)), 4, 1)


class TestRuleExecution(unittest.TestCase):
    def assert_cost(self, rt):
        self.assertAlmostEqual(rt.kernel.total_cost_spent,
                               fsum(r.cost for r in rt.kernel.ledger.records.values()))

    def test_settlement_is_atomic_and_shadow_does_not_train(self):
        rt = runtime(trials=2)
        eid = rt.propose_program(accumulator())
        be = rt.bound_exprs[eid]
        first = rt.predict({"x": 2., "feedback.actual": 90.})
        self.assertEqual(first.shadow_preds[eid], 2.)
        self.assertNotIn("feedback.actual", first.node_map)
        with self.assertRaises(ValueError):
            rt.settle(first, float("nan"))
        with self.assertRaises(RuntimeError):
            rt.settle(replace(first), 2.)
        with self.assertRaises(RuntimeError):
            rt.propose_program(accumulator())
        self.assertEqual((be.image, be.shadow_trials, len(rt.kernel.ledger.records)), (None, 0, 1))
        result = rt.settle(first, 2.)
        self.assertEqual(result["execution"]["transitions"], ())
        self.assertEqual(be.image.cells[3], 2.)
        self.assertEqual(rt.propose_program(accumulator()), eid)
        second = rt.predict([3.])
        self.assertEqual(second.shadow_preds, {eid: 5.})
        self.assertIsNone(second.chosen_expr_id)
        self.assertEqual(rt.settle(second, 5.)["promoted"], [eid])
        memory = rt.executor.memory
        self.assertEqual((memory.transitions.count, dict(memory.latest)), (0, {}))

        old = be.image
        for x in [100., 8.]:
            self.assertEqual(rt.executor.preview({"x": x}), 5. + x)
            self.assertIs(old, be.image)
        f = rt.predict([4.])
        self.assertEqual((f.formal_pred, f.origin_ref), (9., be.origin_ref))
        self.assertIs(old, be.image)
        report = rt.settle(f, 10.)
        with self.assertRaises(RuntimeError):
            rt.settle(f, 99.)
        transitions = report["execution"]["transitions"]
        self.assertEqual([s["action"] for s in transitions], ["add", "copy"])
        self.assertEqual([s["context"]["after"] for s in transitions], [9., 10.])
        self.assertEqual(memory.transitions.count, 2)
        self.assertEqual(be.live_uses, 1)
        records = rt.kernel.ledger.records
        live = records[be.image_ref]
        self.assertEqual((live.phase, live.version, live.status), ("feedback", eid, "executed"))
        self.assertEqual(records[live.parents[0]].phase, "predict")
        self.assertEqual(records[be.origin_ref].kind, "propose_program")
        self.assert_cost(rt)
        next_fact = rt.predict([1.])
        self.assertEqual((next_fact.formal_pred, next_fact.node_map["vm.context.after"]), (11., 10.))

    def test_feedback_fault_discards_prediction_writes_and_credit(self):
        rt = runtime()
        base = accumulator()
        # A nonzero label attempts an invalid write to a read-only port.
        tape = Tape.assemble([0, 0, 0, 0], [base.tape.word(0), instruction("copy", 2, 5, when=5)])
        eid = rt.propose_program(replace(base, tape=tape))
        be = rt.bound_exprs[eid]
        rt.settle(rt.predict([2.]), 2.)
        self.assertEqual((be.status, be.image, be.shadow_trials), ("archived", None, 0))
        rt.propose_program(replace(base, tape=tape))
        rt.settle(rt.predict([0.]), 0.)
        self.assertEqual(be.status, "active")
        old = be.image
        live = rt.predict([3.])
        self.assertEqual(live.chosen_expr_id, eid)
        result = rt.settle(live, 3.)
        self.assertEqual(result["execution"]["failed"], {eid: "fault"})
        self.assertEqual((be.live_uses, result["royalties"], rt.executor.memory.transitions.count), (0, [], 0))
        self.assertIs(be.image, old)
        self.assertFalse(be.shadow_verified)
        steps = [r for r in rt.kernel.ledger.records.values() if r.kind == "step"]
        self.assertEqual([s.status for s in steps[-2:]], ["rolled_back", "rolled_back"])
        self.assert_cost(rt)

    def test_limit_and_missing_inputs_are_distinct(self):
        rt = runtime(max_program_steps=3)
        program = replace(accumulator(), limit=3)
        for bad in (accumulator(), replace(program, inputs=(("missing", 2),))):
            with self.assertRaises(ValueError):
                rt.propose_program(bad)
        self.assertFalse(rt.kernel.ledger.records)
        absent = rt.propose_program(replace(program, inputs=(("vm.context.after", 2),)))
        loop = Tape.assemble([0, 0, 0], [instruction("copy", 0, 2)])
        timeout = rt.propose_program(RuleProgram(loop, (), 4, 1, 3))
        receipt = rt.predict([1.])
        self.assertFalse(receipt.shadow_preds)
        result = rt.settle(receipt, 1.)
        self.assertEqual(result["execution"]["failed"], {timeout: "limit"})
        self.assertEqual(rt.bound_exprs[absent].status, "shadow")
        self.assertEqual(rt.bound_exprs[absent].shadow_trials, 0)
        self.assert_cost(rt)

    def test_recalibration_changes_only_future_receipts(self):
        rt = runtime()
        origin = rt.kernel.ledger.record(0, "study", "study").ref
        be = BoundExpression("r", ExprNode("var", "x"), origin, scale=2., bias=1., status="active")
        rt.store.register_bound_expr(be)
        f = rt.predict([2.])
        be.bias = -10.
        rt.settle(f, 5.)
        self.assertEqual(f.formal_pred, 5.)
        self.assertEqual(rt.predict([2.]).formal_pred, -6.)

    def test_study_reports_oversized_expression_without_creating_a_stuck_trial(self):
        rt = SelfGrowingRuntime(("x",), kernel_config=KernelConfig(max_program_cells=8))
        reasons = []
        for x in np.random.default_rng(13).normal(size=48):
            report = rt.settle(rt.predict([x]), x*x)["processor"]
            if report.get("diagnosis") == "invalid_program":
                reasons.append(report["reason"])
        self.assertIn("program exceeds kernel budget", reasons)
        self.assertFalse(rt.bound_exprs)
        self.assert_cost(rt)

    def test_replay_restores_only_the_chosen_archive_and_never_trains(self):
        rt = runtime()
        eid = rt.propose_program(accumulator())
        be = rt.bound_exprs[eid]
        for x, y in [(2., 2.), (3., 5.)]:
            rt.settle(rt.predict([x]), y)
        self.assertTrue(be.shadow_verified)
        self.assertEqual(rt.executor.memory.transitions.count, 2)
        original = be.image
        be.status = "archived"
        for x, y in [(1., 6.), (2., 8.), (3., 11.)]:
            forecast = rt.predict([x])
            report = rt.settle(forecast, y)
        self.assertNotIn("vm.context.after", forecast.node_map)
        self.assertEqual(forecast.node_map["vm.age"], 2.)
        self.assertIs(be.image, original)
        woken = rt.kernel.wake_for_fact(rt.atomics, report)
        self.assertEqual(woken, [eid])
        self.assertEqual(be.image.cells[3], 11.)
        self.assertEqual(rt.kernel.ledger.records[be.image_ref].kind, "replay_program")
        self.assertEqual(rt.executor.memory.transitions.count, 2)
        self.assertEqual(be.live_uses, 1)
        self.assertAlmostEqual(report["replay_cost"], 6 * rt.kernel.config.eval_cost)
        self.assert_cost(rt)
        self.assertEqual(rt.predict([5.]).formal_pred, 16.)

    def test_replay_skips_missing_ports_and_requires_real_usable_evidence(self):
        rt = runtime()
        producer = rt.propose_program(RuleProgram.compile(ExprNode("var", "x")))
        consumer = rt.propose_program(RuleProgram.compile(ExprNode("var", "vm.context.after")))
        for x in [1., 3., 3.]:
            rt.settle(rt.predict([x]), x)
        writer, reader = (rt.bound_exprs[k] for k in (producer, consumer))
        self.assertTrue(reader.shadow_verified)
        writer.status = reader.status = "archived"
        for x in [2., 5.]:
            rt.settle(rt.predict([x]), -x)
        writer.status = "active"
        for i in range(4):
            f = rt.predict([4.])
            if i == 0:
                self.assertNotIn("vm.context.after", f.node_map)
            r = rt.settle(f, 4.)
            if i == 0:
                self.assertEqual(rt.kernel.wake_for_fact(rt.atomics, r), [])
        self.assertEqual(rt.kernel.wake_for_fact(rt.atomics, r), [consumer])
        self.assertEqual(rt.kernel.ledger.records[reader.image_ref].details["scored"], 4)
        self.assert_cost(rt)

    def test_training_can_replace_coarse_seed_using_its_previous_writes(self):
        learned, control = audit(raw=True), audit(internal=False, raw=True)
        self.assertGreater(control["tail_mae"], .01)
        self.assertLess(learned["tail_mae"], 1e-12)
        i = learned["first_learned_use"]
        before, first, second = learned["events"][i-1:i+2]
        self.assertIn("vm.context.after", learned["rules"][first["source"]])
        self.assertEqual(before["actions"][-1], "copy")
        self.assertEqual(first["previous"], before["actual"])
        self.assertEqual(first["actions"], ["mul"])
        self.assertEqual(second["previous"], first["output"])
        self.assertEqual(second["output"], first["output"] * second["x"])

    def test_ordinary_study_and_discovered_code_share_the_ledger(self):
        result = execution_audit("product", raw=True)
        self.assertIsNone(result["search"])
        self.assertEqual(result["mae"], 0.)
        self.assertEqual(result["actions"], {"mul": result["live_facts"]})
        self.assertNotIn("lift_operator", result["ledger"])
        self.assertGreater(result["steps_by_phase"]["shadow.predict"], 0)
        self.assertAlmostEqual(result["runtime_cost"], result["ledger_cost"])

    def test_winning_fact_does_not_demote_and_replay_resumes_a_learned_program(self):
        result = execution_audit("drift", raw=True)
        events = result["events"]
        self.assertTrue(events[63]["live"])
        self.assertEqual(events[63]["output"], events[63]["actual"])
        self.assertFalse(events[63]["demoted"])
        self.assertTrue(result["woken_at"])
        for i in result["woken_at"]:
            self.assertEqual(events[i]["transitions"], [])
            self.assertTrue(events[i+1]["live"])
        self.assertLess(result["mae"], result["frozen_mae"])
        self.assertAlmostEqual(result["runtime_cost"], result["ledger_cost"])
