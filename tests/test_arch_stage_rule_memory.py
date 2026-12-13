"""Cross-fit competition on anonymous transitions, without simulated credit."""
import unittest
from copy import deepcopy

import numpy as np
from core.arch import StageBridge, Signal, Transition

from core.arch.stage_rule_memory import compare


def batch(first, offset=0., invert=False):
    rows = []
    for ep in range(first, first + 20):
        side = ep % 2
        x = np.array([offset, 0., 0.])
        for step in range(8):
            y = x.copy()
            y[0] += (.04 if side else -.04) * (1 if step < 4 else -1)
            if step == 6:
                y[1 if side else 2] = 3.
            rows.append(Transition(x, side, y, Signal(float(side ^ invert), 0., step == 7),
                                   ep, step))
            x = y
    return rows


class RuleMemoryTests(unittest.TestCase):
    def test_single_outcome_cannot_displace_a_compatible_incumbent(self):
        bridge = StageBridge(rule_memory=True, partition_memory=True)
        rows = batch(0)
        bridge.fit(rows)
        rows += batch(20, .02)
        bridge.fit(rows)
        live = bridge.exit_conditions.copy()
        waiting = bridge.rule_memory.shadow.copy()
        self.assertTrue(waiting)
        bridge.fit(rows + batch(40, .1)[:8])
        self.assertEqual(bridge.exit_conditions, live)
        self.assertEqual(bridge.rule_memory.shadow, waiting)
        self.assertTrue(all(e["held"] for e in bridge.rule_memory.report["events"]))

    def test_competition_uses_only_the_next_batch(self):
        bridge = StageBridge(rule_memory=True)
        edge = "start", "jump_1"
        first = batch(0)
        second = batch(20, .02)
        bridge.fit(first)
        incumbent = bridge.exit_conditions[edge]
        bridge.fit(second)
        self.assertEqual(bridge.exit_conditions[edge].terms, incumbent.terms)
        trial = bridge.rule_memory.shadow[edge]
        self.assertAlmostEqual(trial.threshold, .02)
        self.assertTrue(all(e["samples"] == 20 for e in bridge.rule_memory.report["events"]))
        bridge.fit(second + batch(40, .095))
        self.assertEqual(bridge.exit_conditions[edge].terms, trial.terms)
        for event in bridge.rule_memory.report["events"]:
            self.assertEqual(event["status"], "promoted")
            self.assertEqual(event["samples"], 20)
            self.assertEqual(event["gains"], (-.25, .25))
        self.assertFalse(bridge._route_beliefs)
        self.assertFalse(bridge.passage_credit)

    def test_no_duplicate_or_frozen_updates(self):
        bridge = StageBridge(rule_memory=True)
        bridge.fit(batch(0))
        bridge.fit(batch(20, .02))
        frozen = deepcopy(vars(bridge.rule_memory))
        bridge.fit(batch(20, .02))
        self.assertEqual(vars(bridge.rule_memory), frozen)
        with bridge.evaluation():
            bridge.begin_episode()
            bridge.observe_step(np.zeros(3), np.ones(3), Signal(done=True), True)
            with self.assertRaises(RuntimeError):
                bridge.fit(batch(40))
        self.assertEqual(vars(bridge.rule_memory), frozen)
        bridge.fit([r for r in batch(40) if r.step > 0])
        self.assertEqual(bridge.rule_memory.report["fresh_episodes"], 0)

    def test_reward_reversal_cannot_change_predictor_or_winner(self):
        bridges = [StageBridge(rule_memory=True) for _ in range(2)]
        for i, offset in enumerate((0., .02, .095)):
            for flip, bridge in enumerate(bridges):
                bridge.fit(batch(i * 20, offset, bool(flip)))
                bridge.begin_episode()
            a, b = bridges
            self.assertEqual(a.exit_conditions, b.exit_conditions)
            self.assertEqual(a.rule_memory.report, b.rule_memory.report)
            self.assertNotEqual(a.demand.stage_signal, b.demand.stage_signal)

    def test_credit_survives_only_for_same_rule_and_schema(self):
        b = StageBridge(rule_memory=True)
        b.fit(batch(0))
        for _ in range(2):
            b.begin_episode()
            x = np.array([-.04, 0., 0.])
            y = np.array([.04, 0., 0.])
            b.record_decision(x, 1, {1: y})
            b.observe_step(x, y, Signal(), False, action=1)
            b.observe_step(y, np.array([.04, 3., 0.]), Signal(), False)
        b.begin_episode()
        key = b.return_key()
        self.assertGreater(b._credit_weight(b.demand), 0)
        b.fit(batch(20, .02))
        b.begin_episode()
        self.assertEqual(b.return_key(), key)
        self.assertEqual(b.factor_evidence(b.demand).support, 2)
        b.fit(batch(40, .095))
        b.begin_episode()
        self.assertNotEqual(b.return_key(), key)
        self.assertEqual(b._credit_weight(b.demand), 0.)
        self.assertEqual(len(b._route_beliefs), 1)

    def test_one_outcome_cannot_validate_even_with_a_brier_gain(self):
        bridge = StageBridge(rule_memory=True)
        bridge.fit(batch(0))
        rule = bridge.exit_conditions["start", "jump_1"]
        trial = compare("start", "jump_1", (rule,), np.array([[.04], [.04], [-.04]]),
                        ["jump_1"] * 3, .1, 3)
        self.assertGreater(trial.gains[0], 0.)
        self.assertIsNone(trial.winner)

    def test_no_forward_transfer_when_cut_moves(self):
        b = StageBridge(rule_memory=True)
        b.fit(batch(0))
        # The old high threshold hides a cut which the next detector sees.
        b._jump_thresholds[1] = 10.
        b.fit(batch(20, .02))
        self.assertTrue(any(e["status"] == "boundary_changed"
                            for e in b.rule_memory.report["events"]))
        self.assertFalse(b.rule_memory.shadow)
