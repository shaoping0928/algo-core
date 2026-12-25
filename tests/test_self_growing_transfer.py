"""Cross-runtime operator transfer must keep provenance and credit local."""
from dataclasses import asdict
import unittest

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing import SelfGrowingControlAgent
from core.self_growing.operators import ExprNode, LiftedOperator


def _operator(origin, name="sq"):
    return LiftedOperator(
        "OP001", 1, ExprNode("call", name, (ExprNode("param", 0),)), origin,
        status="active", live_uses=19, live_wins=19, live_net_gain=17.0, shadow_trials=10,
    )


def _train(runtime, count):
    rng = np.random.default_rng(17)
    for _ in range(count):
        x = rng.normal(size=2)
        receipt = runtime.predict(x)
        runtime.settle(receipt, float(x[0] ** 2 + x[1]))


def _nested():
    child = _operator(FactRef("donor", 2).op("lift", 0), "neg")
    inner = ExprNode("call", child.op_id, (ExprNode("param", 0),))
    parent = LiftedOperator(
        "OP002", 2, ExprNode("call", "add", (ExprNode("call", "sq", (inner,)), ExprNode("param", 1))),
        FactRef("donor", 3).op("lift", 0), status="active",
    )
    return child, parent


class TransferTests(unittest.TestCase):
    def test_export_is_a_snapshot_of_the_donor(self):
        donor = SelfGrowingControlAgent(2, (0, 1))
        _train(donor.risk_engine, 60)
        exported, = donor.export_lifted_operators()
        original = donor.risk_engine.store.op_pool.operators[exported.op_id]
        before = asdict(original)
        exported.live_uses += 1
        exported.status = "archived"
        self.assertEqual(asdict(original), before)

    def test_import_during_pending_prediction_is_rejected_without_side_effects(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        runtime = target.risk_engine
        receipt = runtime.predict([2., 0.])
        self.assertEqual(target.import_lifted_operators([]), 0)
        with self.assertRaises(RuntimeError):
            target.import_lifted_operators(_nested())
        self.assertFalse(runtime.store.op_pool.operators)
        self.assertFalse(runtime.kernel.ledger.records)
        runtime.settle(receipt, 4.)
        self.assertEqual(target.import_lifted_operators(_nested()), 2)

    def test_nested_import_credits_each_executed_local_definition_once(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        runtime = target.risk_engine
        ledger = runtime.kernel.ledger
        self.assertEqual(target.import_lifted_operators(_nested()), 2)
        pool = runtime.store.op_pool
        child, parent = pool.operators.values()
        self.assertEqual(ledger.records[parent.origin_ref].parents, (child.origin_ref,))
        self.assertEqual(pool.dependency_ids([parent.op_id, child.op_id, parent.op_id]),
                         (parent.op_id, child.op_id))
        _train(runtime, 60)
        self.assertGreater(parent.live_uses, 0)
        self.assertEqual(child.live_uses, parent.live_uses)
        credits = ledger.growth_stats[parent.origin_ref].credit_events
        self.assertGreater(credits, 0)
        self.assertEqual(ledger.growth_stats[child.origin_ref].credit_events, credits)

    def test_tight_capacity_keeps_executable_dependencies_and_rejects_overflow(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        runtime = target.risk_engine
        pool = runtime.store.op_pool
        pool.max_active_ops = pool.max_archived_ops = 1
        child, parent = _nested()
        other = _operator(FactRef("elsewhere", 0).op("lift", 0))
        self.assertEqual(target.import_lifted_operators([child, other]), 2)
        self.assertEqual(target.import_lifted_operators([parent, child]), 1)
        composite, = pool.active_operators().values()
        self.assertEqual(composite.eval_args([-3, 2], lifted_ops=pool.operators), 11.)
        self.assertEqual(len(pool.archived_operators()), 1)
        _train(runtime, 24)
        self.assertTrue(any(be.status == "shadow" for be in runtime.store.bound_exprs.values()))
        for _ in range(2):
            before = len(runtime.kernel.ledger.records)
            self.assertEqual(target.import_lifted_operators([other]), 0)
            self.assertEqual(len(runtime.kernel.ledger.records), before)
            self.assertEqual(len(pool.active_operators()), 1)
            self.assertEqual(len(pool.archived_operators()), 1)
            self.assertEqual(composite.eval_args([-3, 2], lifted_ops=pool.operators), 11.)
            _train(runtime, 10)
            self.assertTrue(runtime.store.active_exprs())

    def test_oversized_batch_matching_the_full_pool_does_not_repeat_origins(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        pool = target.risk_engine.store.op_pool
        pool.max_active_ops = pool.max_archived_ops = 1
        child, parent = _nested()
        other = _operator(FactRef("other", 0).op("lift", 0))
        self.assertEqual(target.import_lifted_operators([child, parent]), 2)
        for batch in ([child, other, parent], [parent, other, child]):
            self.assertEqual(target.import_lifted_operators(batch), 0)
        self.assertEqual(len(pool.operators), 2)
        self.assertEqual(len(target.risk_engine.kernel.ledger.records), 2)

    def test_first_live_execution_and_subsequent_settlements(self):
        donor = SelfGrowingControlAgent(2, (0, 1), stream="donor")
        _train(donor.risk_engine, 60)
        exported = donor.export_lifted_operators()
        self.assertEqual(len(exported), 1)
        original = asdict(exported[0])

        target = SelfGrowingControlAgent(2, (0, 1), stream="target")
        runtime = target.risk_engine
        ledger = runtime.kernel.ledger
        self.assertEqual(target.import_lifted_operators(exported), 1)
        clone, = runtime.store.op_pool.operators.values()
        self.assertFalse(runtime.store.active_exprs())
        _train(runtime, 60)

        uses = [rec for rec in ledger.records.values()
                if rec.kind == "apply_expr" and clone.origin_ref in rec.parents]
        self.assertGreater(len(uses), 1)
        self.assertTrue(any(
            rec.kind == "promote_expr" and rec.target == uses[0].target
            and rec.ref.fact.index < uses[0].ref.fact.index
            for rec in ledger.records.values()
        ))
        self.assertEqual(runtime.kernel.fact_clock, 60)
        self.assertEqual(len(runtime.kernel._v2_transitions), 60)
        self.assertEqual(clone.live_uses, len(uses))
        self.assertGreater(ledger.growth_stats[clone.origin_ref].credit_events, 0)
        for ref, _ in ledger.ancestors(uses[0].ref):
            self.assertIn(ref, ledger.records)
            self.assertEqual(ref.fact.stream, "target")
        self.assertEqual(asdict(exported[0]), original)

    def test_same_stream_address_collision_cannot_credit_unrelated_local_origin(self):
        target = SelfGrowingControlAgent(2, (0, 1), stream="same")
        runtime = target.risk_engine
        ledger = runtime.kernel.ledger
        local = ledger.record(0, "lift", "lift_operator", is_growth_origin=True)
        source = _operator(FactRef("same", 0).op("lift", 0))
        self.assertEqual(source.origin_ref, local.ref)
        self.assertEqual(target.import_lifted_operators([source, source]), 1)
        clone, = runtime.store.op_pool.operators.values()
        self.assertNotEqual(clone.origin_ref, local.ref)
        origin = ledger.records[clone.origin_ref]
        self.assertEqual(origin.kind, "import_operator")
        self.assertEqual(origin.ref.fact, FactRef("same", runtime.kernel.fact_clock))
        self.assertEqual(origin.target, clone.op_id)
        self.assertEqual(origin.parents, ())
        self.assertEqual(origin.details["source_ref"], asdict(source.origin_ref))
        self.assertEqual(origin.details["source_op_id"], source.op_id)
        self.assertEqual((clone.live_uses, clone.live_net_gain, clone.shadow_trials), (0, 0.0, 0))
        self.assertEqual(clone.newborn_trials_remaining, runtime.gcfg.newborn_trials)
        self.assertEqual(ledger.growth_stats[clone.origin_ref].credit_events, 0)

        use = ledger.record(1, "exec", "apply_expr", parents=(clone.origin_ref,))
        ledger.credit_royalty(use.ref, use.ref.fact, 1.0)
        self.assertEqual(target.import_lifted_operators([source]), 0)
        self.assertEqual(len(ledger.records), 3)
        self.assertEqual(ledger.growth_stats[clone.origin_ref].credit_events, 1)
        self.assertEqual(ledger.growth_stats[local.ref].credit_events, 0)

    def test_reused_donor_id_and_repeated_import_of_archived_operator(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        pool = target.risk_engine.store.op_pool
        pool.max_active_ops = 1
        first = _operator(FactRef("source1", 18).op("lift", 0))
        second = _operator(FactRef("source2", 21).op("lift", 0), "abs")
        self.assertEqual(target.import_lifted_operators([first]), 1)
        saved, = pool.operators.values()
        self.assertEqual(target.import_lifted_operators([second]), 1)
        self.assertEqual(len(pool.operators), 2)
        self.assertIs(pool.operators[saved.op_id], saved)
        self.assertEqual(len(pool.active_operators()), 1)
        self.assertEqual(target.import_lifted_operators([first, second]), 0)
        self.assertEqual(saved.status, "archived")
        self.assertEqual(pool.wakeups, 0)
        self.assertEqual(len(target.risk_engine.kernel.ledger.records), 2)

    def test_foreign_and_future_parents_are_still_rejected(self):
        target = SelfGrowingControlAgent(2, (0, 1), stream="here")
        ledger = target.risk_engine.kernel.ledger
        for fact in (FactRef("elsewhere", 0), FactRef("here", 5)):
            with self.assertRaisesRegex(ValueError, "foreign or future"):
                ledger.record(0, "exec", "apply_expr", parents=(fact.op("lift", 0),))

    def test_nested_import_never_calls_an_unrelated_local_operator_by_name(self):
        target = SelfGrowingControlAgent(2, (0, 1))
        runtime = target.risk_engine
        pool = runtime.store.op_pool
        local = runtime.kernel.ledger.record(0, "lift", "lift_operator", is_growth_origin=True)
        pool.register_shadow(_operator(local.ref, "abs"))
        child = _operator(FactRef("donor", 10).op("lift", 0))
        parent = LiftedOperator(
            "OP002", 1,
            ExprNode("call", "abs", (ExprNode("call", "OP001", (ExprNode("param", 0),)),)),
            FactRef("donor", 11).op("lift", 0), status="active",
        )
        self.assertEqual(target.import_lifted_operators([parent]), 0)
        self.assertEqual(target.import_lifted_operators([parent, child]), 2)
        self.assertEqual(target.import_lifted_operators([parent, child]), 0)
        composite, = [op for op in pool.operators.values() if op.body.depth() == 2]
        self.assertEqual(composite.eval_args([-3], lifted_ops=pool.operators), 9.0)

    def test_ambiguous_child_reference_does_not_pick_a_definition_by_order(self):
        first = _operator(FactRef("same", 3).op("lift", 0))
        second = _operator(FactRef("same", 4).op("lift", 0), "abs")
        parent = LiftedOperator(
            "OP002", 1, ExprNode("call", "OP001", (ExprNode("param", 0),)),
            FactRef("same", 5).op("lift", 0),
        )
        for batch in ([first, second, parent], [parent, second, first]):
            target = SelfGrowingControlAgent(2, (0, 1))
            self.assertEqual(target.import_lifted_operators(batch), 2)
            pool = target.risk_engine.store.op_pool
            self.assertEqual({op.body.value for op in pool.operators.values()}, {"abs", "sq"})
