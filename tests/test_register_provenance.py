"""A register source is the write that supplied the value, never a slot ID."""
import unittest

import numpy as np

from core.arch import ExperienceTree, RegisterConfig, Signal, SystemConfig, Transition
from core.arch.decision_registers import DecisionRegisters
from core.arch.factory import build_reference_q_system
from core.arch.register_provenance import record_registers
from core.arch.toy import CueDelayWalk
from tests.test_decision_registers import state


class RegisterProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tree = ExperienceTree(frame_window=1)
        self.log = self.tree.enable_provenance("cue", capacity=3)
        # The next episode starts at absolute frame 1, with a gap in episode IDs.
        self.tree.append(Transition(np.zeros(1), 0, np.zeros(1), Signal(done=True), 1, 0))

    def record(self, event, gain=None):
        ep, step = event.before
        self.tree.append(Transition(np.array([event.query[0][2]]), 0, np.zeros(1), Signal(), ep, step))
        batch = self.log.collect(len(self.tree.frames) - 1)
        record_registers(batch, self.tree, self.tree.frames[-1],
                         dict(register_step=event, register_self_supervised_gain=gain))
        self.log.commit(batch)
        return self.log.events(batch.fact.index)[0]

    def test_merge_becomes_the_next_writer_and_only_actual_reads_have_gain(self):
        model = DecisionRegisters(RegisterConfig(self_observed_control=True, slots=1,
                                                  exploration=0.), [(0, 0)], action_space=(0, 1))
        model.observation_weight = np.zeros((6, 1))
        model.observation_weight[2, 0] = 1.
        session = model.episode(9)
        policy = model.self_observed_policy
        records = []
        for i, (kind, value) in enumerate(zip(("bypass", "write", "read", "merge", "read"),
                                              (1., 3., 2., 4., 5.))):
            if i:
                policy.coef[kind][0] = 10. * i
            active, decision = session.decide(state(value))
            gain = session.settle_self_supervised(active, 0, [0.])
            records.append(self.record(decision, gain))
            self.assertEqual(records[-1].details["operation_trace"][0]["kind"], kind)
        bypass, write, read, merge, last = records
        self.assertEqual([r.details["self_supervised_gain"] for r in records],
                         [None, None, -9., -9., -49.])
        self.assertEqual((bypass.work, bypass.cost, merge.work, merge.cost), (0, 0., 2, 2.))
        self.assertEqual(self.log.status(write.ref), "expired")
        self.assertEqual(self.log.users(write.ref), (read, merge))
        self.assertEqual(self.log.users(merge.ref), (last,))
        self.assertEqual(last.reads, ((4, 5),))
        self.assertEqual(last.details["read"], merge.details["derived"])

    def test_pair_preserves_both_writers_in_read_order_across_expiry(self):
        session = DecisionRegisters(RegisterConfig(second="always"), [(0, 0)]).episode(7)
        records = [self.record(session.decide(state(x))[1], gain=.5) for x in range(5)]
        first, second, *pairs = records
        self.assertEqual(second.parents, (first.ref,))
        for record in pairs:
            self.assertEqual(record.parents, (first.ref, second.ref))
            self.assertEqual(record.reads, ((1, 2), (2, 3)))
            self.assertIsNone(record.details["self_supervised_gain"])
        self.assertEqual(self.log.users(first.ref.fact), tuple(pairs))
        self.assertEqual(self.log.users(second.ref), tuple(pairs))

    def test_missing_writer_keeps_the_fact_and_measured_zero(self):
        session = DecisionRegisters(RegisterConfig(second="always", budget=1), [(0, 0)]).episode(7)
        session.decide(state(1.))
        self.tree.append(Transition(np.ones(1), 0, np.zeros(1), Signal(), 7, 0))
        # Recording began after the write. A read still has a valid fact
        # address and its own measured result, but no observed operation.
        record = self.record(session.decide(state(0.))[1], gain=0.)
        self.assertEqual(record.reads, ((1, 2),))
        self.assertFalse(record.parents)
        self.assertEqual(record.details["self_supervised_gain"], 0.)

    def test_absent_or_mismatched_decision_is_not_attached(self):
        _, decision = DecisionRegisters(RegisterConfig(), [(0, 0)]).episode(2).decide(state(0.))
        batch = self.log.collect(0)
        for info in ({}, dict(register_step=decision)):
            record_registers(batch, self.tree, self.tree.frames[-1], info)
        self.assertFalse(batch.operations)

    def test_live_export_leaves_actions_learning_and_monitor_unchanged(self):
        def system(stream):
            return build_reference_q_system(
                lambda seed: CueDelayWalk(seed, delay=5),
                SystemConfig(seed=41, epsilon=.35, experience_tree=True, monitor_operations=True,
                             provenance=stream),
                registers=RegisterConfig(self_observed_control=True, exploration=.25))

        base, traced = system(None), system("host")
        log = traced.experience_tree.provenance
        original, recorded = [], []
        for _ in range(2):
            for host, rows in ((base, original), (traced, recorded)):
                rows.extend(host.collect_round(96))
                host.fit(rows)
        self.assertEqual([r.action for r in original], [r.action for r in recorded])
        for key in ("register_step", "register_q", "register_self_supervised_gain"):
            self.assertEqual([r.info[key] for r in original], [r.info[key] for r in recorded])
        self.assertEqual(list(base.experience_tree.frames), list(traced.experience_tree.frames))
        np.testing.assert_array_equal(base.value.weights, traced.value.weights)
        self.assertEqual(base.operation_monitor.report(), traced.operation_monitor.report())
        receipts = [log.get(row.info["fact_ref"].op("register", 0)) for row in recorded]
        gains = [r.details["self_supervised_gain"] for r in receipts
                 if r.details["self_supervised_gain"] is not None]
        self.assertTrue(gains)
        self.assertAlmostEqual(sum(gains), traced.operation_monitor.report()["register_read"]["gain_sum"])
        before = log.dump()
        traced.evaluate(worlds=2)
        self.assertEqual(before, log.dump())
