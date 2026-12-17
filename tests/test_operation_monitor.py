"""Internal operation witnesses come only from committed factual feedback."""
import json
import unittest
from dataclasses import replace

import numpy as np

from core.arch import RegisterConfig, State
from core.arch.decision_registers import DecisionRegisters
from core.arch.operation_monitor import OperationMonitor
from core.arch.transition_kernel import TransitionKernel
from tests.test_decision_registers import state
from tests.test_stage_recall import commit, demand, prefix, train
from tests.test_world_rules import system_for


class OperationMonitorTests(unittest.TestCase):
    def setUp(self):
        self.kernel = TransitionKernel(max_episodes=4, max_feedback=4)
        self.monitor = OperationMonitor(self.kernel)

    def test_world_rules_record_only_selected_coordinates_without_learning_twice(self):
        system = system_for()
        system.fit(system.collect_round(96))
        rows = system.collect_round(160)
        bank = system.world.rule_bank
        before = [(m.clock, m.feedback_count) for m in bank.learners]
        for row in rows:
            self.assertTrue(self.monitor.observe(row.episode, row.step, row.info))
        for row in rows:
            self.assertFalse(self.monitor.observe(row.episode, row.step, row.info))
        self.assertEqual(before, [(m.clock, m.feedback_count) for m in bank.learners])
        facts = [r.info["rule_feedback"] for r in rows if not r.signal.done]
        chosen = [entry for fact in facts for entry in fact["selected"].values()]
        stats = self.monitor.report()["world_rule"]
        self.assertGreater(stats["count"], 4)
        self.assertEqual(stats["forecast_frames"], len(facts))
        self.assertEqual(stats["count"], len(chosen))
        self.assertAlmostEqual(stats["gain_sum"], sum(x["gain"] for x in chosen))
        self.assertAlmostEqual(stats["frame_gain_sum"], stats["gain_sum"] / 2)
        self.assertEqual(len(self.kernel.feedback), 4)
        trace = self.kernel.episodes[-1]
        self.assertEqual(trace.transition_id, "operation.world_rule")
        self.assertEqual(trace.state_before.values["expression"], chosen[-1]["expression"])
        self.assertNotIn("gain", trace.state_before.values)
        self.assertEqual(trace.result.outputs["prediction"], chosen[-1]["prediction"])

    def test_register_write_placeholder_and_missing_gain_do_not_earn_credit(self):
        registers = DecisionRegisters(RegisterConfig(self_observed_control=True, slots=1,
                                                      budget=2, exploration=0.),
                                      [(0, 0)], action_space=(0, 1))
        registers.observation_weight = np.zeros((6, 1))
        registers.observation_weight[2, 0] = 1.
        policy = registers.self_observed_policy
        session = registers.episode(0)
        policy.coef["write"][0] = 10.
        initial, write = session.decide(state(1.))
        skipped = session.settle_self_supervised(initial, 0, [1.])
        self.assertEqual(skipped, 0.)
        self.monitor.observe(0, 0, dict(register_step=write, register_self_supervised_gain=skipped))
        policy.coef["read"][0] = 10.
        active, event = session.decide(state(1.))
        gain = session.settle_self_supervised(active, 0, [0.])
        self.assertLess(gain, 0.)
        self.monitor.observe(0, 1, dict(register_step=event, register_self_supervised_gain=gain))
        self.monitor.observe(0, 2, dict(register_step=replace(event, before=(0, 2)),
                                        register_self_supervised_gain=None))
        self.assertEqual(policy.updates["write"], 1)
        stats = self.monitor.report()["register_read"]
        self.assertEqual((stats["count"], stats["negative"], stats["unscored"]), (1, 1, 1))
        self.assertEqual(self.kernel.episodes[0].state_before.values["source"], 0)
        self.assertEqual(self.kernel.feedback[0].gain, gain)

    def test_stage_recall_requires_a_witness_for_the_executed_action(self):
        recall = train()
        tree = prefix(6)
        query = recall.prepare(tree, 6, State([0.]), demand())
        query.stage_states(np.zeros((2, 1)), [0, 1])
        query.begin(1, [0.])
        commit(tree, 6, 2, 0., 1, 1.)
        query.settle(tree.frames[-1])
        info = dict(stage_recall=query.trace, stage_recall_audit=query.audit)
        self.monitor.observe(6, 2, dict(info, search_feedback=dict(action=1)))
        self.monitor.observe(6, 3, dict(info, action=0))
        self.monitor.observe(6, 4, dict(info, action=1, stage_recall_audit=dict(query.audit, applied=False)))
        self.monitor.observe(6, 5, dict(info, action=1, stage_recall_audit=dict(skipped="stale_prefix")))
        stats = json.loads(json.dumps(self.monitor.report(), allow_nan=False))["stage_recall"]
        self.assertEqual((stats["count"], stats["positive"], stats["unconfirmed"]), (1, 1, 3))
        self.assertEqual(self.kernel.episodes[0].result.outputs["path"], query.trace[1])
        self.assertEqual(stats["mean_gain"], query.audit["baseline_loss"] - query.audit["prediction_loss"])
