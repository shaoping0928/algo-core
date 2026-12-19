"""Cross-fit competition on anonymous transitions, without simulated credit."""
import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np
from core.arch import StageBridge, Signal, Transition
from core.arch.concepts import ConceptGraph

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
    def test_no_incumbent_keeps_new_proposals_and_no_edge_drops_old_rules(self):
        b = StageBridge(rule_memory=True, partition_memory=True)
        reference = StageBridge(partition_memory=True)
        for bridge in (b, reference):
            bridge.fit(batch(0)[:32])
            self.assertFalse(bridge.exit_conditions)
            bridge.fit(batch(20, .02))
        self.assertTrue(b.exit_conditions)
        self.assertEqual(b.exit_conditions, reference.exit_conditions)
        self.assertFalse(b.rule_memory.report["events"])
        schema = b.cut_schema()
        b.fit(batch(40)[:6] + batch(41)[:6])
        self.assertEqual(b.cut_schema(), schema)
        self.assertFalse(b.transition_counts)
        self.assertFalse(b.exit_conditions)
        self.assertFalse(b.rule_memory.shadow)

    def test_unobserved_edge_keeps_compatible_incumbent_and_frozen_shadow(self):
        b = StageBridge(rule_memory=True, partition_memory=True)
        b.fit(batch(0))
        rows = batch(20, .02)
        b.fit(rows)
        live = b.exit_conditions.copy()
        waiting = b.rule_memory.shadow.copy()
        self.assertTrue(waiting)
        # Neither a clipped head nor a prefix without an exit can decide
        # between the two thresholds, even if replay refits the challenger.
        for fresh_count, extra in enumerate((batch(40, .04)[1:8], batch(41, .04)[:3])):
            b.fit(rows + extra)
            self.assertEqual(b.exit_conditions, live)
            self.assertEqual(b.rule_memory.shadow, waiting)
            report = b.rule_memory.report
            self.assertEqual(report["fresh_episodes"], fresh_count)
            self.assertEqual(len(report["events"]), len(live))
            for event in report["events"]:
                self.assertEqual((event["status"], event["samples"]), ("unobserved", 0))
                self.assertTrue(event["held"])
        b.fit(rows + batch(42, .095))
        for edge, shadow in waiting.items():
            self.assertEqual(b.exit_conditions[edge].terms, shadow.terms)
        self.assertTrue(all(e["status"] == "promoted" for e in b.rule_memory.report["events"]))

    def test_absent_source_cannot_reinterpret_an_old_condition_input(self):
        edge = "start", "jump_1"
        for change in ("same", "missing", "replaced", "projection", "schema", "width"):
            with self.subTest(change=change):
                b = StageBridge(rule_memory=True)
                graph = ConceptGraph()
                x = graph.add("input", value=0)
                graph.roots = [graph.add("abs", x)]
                b.fit(batch(0), concepts=graph)
                if change == "projection":
                    # Simulate a previous layout where slot 3 was projected.
                    b._condition_width = b._ext_dim
                    b._shared = None
                guard = replace(b.exit_conditions[edge], extra=((3, True, False, .01),))
                b.exit_conditions[edge] = guard
                rows = batch(0) + batch(20, .04)[:3]
                if change == "missing":
                    graph = None
                elif change == "replaced":
                    graph.roots = [graph.add("mul", x, x)]
                elif change == "schema":
                    b._jump_thresholds[1] = 10.
                elif change == "width":
                    rows = [replace(r, obs=np.append(r.obs, 0.), next_obs=np.append(r.next_obs, 0.))
                            for r in rows]
                b.fit(rows, concepts=graph)
                self.assertEqual(b.exit_conditions.get(edge) == guard, change == "same")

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
        b.fit(batch(20, .02) + batch(40, .04)[1:8])
        b.begin_episode()
        self.assertEqual(b.return_key(), key)
        self.assertEqual(b.factor_evidence(b.demand).support, 2)
        self.assertGreater(b._credit_weight(b.demand), 0)
        b.fit(batch(42, .095))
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
