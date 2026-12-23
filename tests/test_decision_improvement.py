"""An initial decision can be challenged, validated, withdrawn and relearned."""
from dataclasses import replace
from itertools import islice
import pickle
import unittest
from unittest.mock import patch

from core.arch import DecisionImprover, RetentionConfig
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from probes.pointer_retention_probe import controller, stream, _issue
from probes.retention_improvement_probe import run


class ImprovementTests(unittest.TestCase):
    def test_relation_is_discovered_then_validated_then_reversed(self):
        model = DecisionImprover(("left", "right"), window=4, capacity=8)
        for i in range(28):
            x, y = divmod(i % 4, 2)
            choice = model.decide((x, y), True)
            if i < 12:
                self.assertTrue(choice.suggested)
                self.assertEqual(choice.trial, None if i < 4 else x == y)
            if i == 12:
                self.assertEqual(model.active.expression[1], ("eq", "left", "right"))
                # The relation also applies outside the range used to fit it.
                self.assertFalse(model.decide((100, 200), True).suggested)
                self.assertTrue(model.decide((100, 100), True).suggested)
                # A branch with no measured improvement keeps the initial answer.
                self.assertFalse(model.decide((100, 100), False).suggested)
            if i == 20:
                self.assertIsNone(model.active)
                self.assertTrue(model.decide((100, 200), True).suggested)
            gain = (1 if x == y else -1) * (1 if i < 12 else -1)
            model = model.updated(choice, gain)
        events = [e["action"] for e in model.events if e["action"] != "proposed"]
        self.assertEqual(events, ["promoted", "retired", "promoted"])
        self.assertFalse(model.decide((100, 100), True).suggested)
        self.assertTrue(model.decide((100, 200), True).suggested)
        self.assertEqual(len(model.history), 8)

    def test_disjoint_evidence_ties_and_both_directions(self):
        for initial in (True, False):
            gain = -1 if initial else 1
            model = DecisionImprover(("load",), window=4, capacity=8)
            for _ in range(8):
                model = model.updated(model.decide((0,), initial), gain)
            self.assertIsNone(model.active)
            self.assertIsNotNone(model.candidate)
            saved = pickle.dumps(model)
            alternative = model
            for _ in range(4):
                alternative = alternative.updated(alternative.decide((0,), initial), 0)
            self.assertIsNone(alternative.active)
            self.assertIn("rejected", [e["action"] for e in alternative.events])
            self.assertEqual(pickle.dumps(model), saved)
            for _ in range(4):
                model = model.updated(model.decide((0,), initial), gain)
            self.assertEqual(model.decide((0,), initial).suggested, not initial)

    def test_receipts_are_bound_to_layout_and_revision(self):
        model = DecisionImprover(("x",))
        decision = model.decide((0,), True)
        with self.assertRaises(ValueError):
            DecisionImprover(("y",)).updated(decision, 1)
        with self.assertRaises(ValueError):
            model.updated(decision, 0).updated(decision, 1)
        with self.assertRaises(ValueError):
            model.updated(replace(decision, suggested=False), 1)
        with self.assertRaises(ValueError):
            model.updated(decision, float("nan"))
        with self.assertRaises(ValueError):
            model.decide((float("inf"),), False)
        with self.assertRaises(ValueError):
            RetentionConfig(improvement=True)


class RetentionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = warm_source()
        # Supply anonymous paired feedback, without object IDs or task labels.
        model = controller("parity", "live", defer=True, improvement="shadow").rules.retention.improver
        for _ in range(3 * model.window):
            model = model.updated(model.decide((0,) * len(model.names), True), -1)
        cls.decline = model

    def test_same_initial_policy_shadow_and_live_have_opposite_factual_branches(self):
        original = pickle.dumps((self.source, self.decline))
        off, _, base = run("binding", 4014, self.source, "off")
        shadow, _, trace = run("binding", 4014, self.source, "shadow", self.decline)
        live, _, _ = run("binding", 4014, self.source, "live", self.decline)
        self.assertEqual(trace, base)
        a, b, c = (result["windows"][0] for result in (off, shadow, live))
        self.assertTrue(a["applied"] and b["applied"] and c["initial"])
        self.assertFalse(b["suggested"] or c["applied"])
        self.assertEqual(a["inputs"], c["inputs"])
        self.assertEqual(a["candidates"], c["candidates"])
        self.assertEqual((b["gain"], c["gain"], c["change_gain"]), (-7, -7, 7))
        self.assertEqual(original, pickle.dumps((self.source, self.decline)))

    def test_failed_settlement_retry_and_transfer_do_not_double_count(self):
        m = controller("binding", "live", source=self.source, defer=True, improvement="live")
        rules = m.rules
        rules.retention = replace(rules.retention, improver=self.decline)
        for i, (rows, ctx, actual) in enumerate(islice(stream("binding", 4014), 10), 1):
            _issue(m, rows, ctx, learn=True)
            if i == 10:
                snapshot = pickle.loads(pickle.dumps(rules))
                with patch.object(DecisionImprover, "updated", side_effect=RuntimeError("abort")):
                    with self.assertRaisesRegex(RuntimeError, "abort"):
                        rules.settle(ctx, actual)
                self.assertIs(rules.retention.improver, self.decline)
                self.assertIsNotNone(rules.pending[0].retention_preview.pending)
                snapshot.settle(ctx, actual)
            rules.settle(ctx, actual)
            if i == 2:
                transferred = controller("binding", "live", source=rules.retention,
                                         defer=True, improvement="shadow").rules.retention
                self.assertIsNone(transferred.active)
                self.assertIs(transferred.improver, self.decline)
        learned = rules.retention.improver
        self.assertEqual(learned.count, self.decline.count + 1)
        self.assertEqual(learned.history, snapshot.retention.improver.history)
        self.assertEqual(learned.history[-1][1:], (True, -7))
        self.assertEqual(learned.active.gains[-1], 7)

    def test_shadow_execution_exploration_and_waiting_are_not_rewritten(self):
        for mode, exploration in (("shadow", 0.), ("live", 1.), ("live", 0.)):
            m = controller("parity", mode, source=self.source, defer=True,
                           improvement="live", exploration=exploration)
            m.rules.retention = replace(m.rules.retention, improver=self.decline)
            for i, (rows, ctx, actual) in enumerate(islice(stream("parity", 2001), 6), 1):
                _issue(m, rows, ctx, learn=True)
                m.observe_result(ctx, actual)
                rt = m.rules.retention
                self.assertIs(rt.improver, self.decline)
                if rt.active:
                    self.assertIsNone(rt.active.decision)
            if mode == "live" and not exploration:
                self.assertEqual(rt.active.choice.action.kind, "defer")
                self.assertTrue(rt.active.applied)
            else:
                self.assertFalse(rt.applied)

    def test_host_exposes_initial_and_learned_votes_and_trains_only_real_action(self):
        system = build_host(self.source, lookahead="live", improvement="live")
        rules = system.planner.stage_recall.rules
        rules.retention = replace(rules.retention, improver=self.decline)
        report = trace_host(system, 9)
        event, = report["events"]
        self.assertEqual(event["lookahead"]["planned"], "swap")
        self.assertTrue(event["improvement"]["initial"])
        self.assertFalse(event["improvement"]["suggested"])
        self.assertEqual(event["action"], "keep")
        nodes = event["next_action_inputs"]
        self.assertEqual(nodes["internal.rule.improvement.initial"], 1.)
        self.assertEqual(nodes["internal.rule.improvement.suggested"], 0.)
        self.assertEqual(nodes["internal.rule.improvement.active"], 1.)
        self.assertEqual(system.internal_transitions.action_counts, dict(keep=1, swap=0, defer=0))
