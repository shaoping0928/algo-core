"""Counterfactual state predictions have a vote, but never factual credit."""
from itertools import islice
import pickle
import unittest
from unittest.mock import patch

from core.arch import (InternalAction, InternalTransitions, Node, NodeBank, NodeDecisionPolicy,
                       PairedOutcome, RetentionConfig, State, SystemConfig)
from core.arch.internal_lookahead import SuccessorValue
from core.arch.pointer_retention import pool_transitions
from probes.internal_lookahead_probe import run
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from probes.pointer_retention_probe import controller, stream, _issue


def _bank():
    return NodeBank([Node(0, "external", "observed", 0, 1, True)])


class SuccessorTests(unittest.TestCase):
    def test_forecast_contrast_can_reverse_a_choice_without_touching_real_edges(self):
        model = InternalTransitions(_bank(), SystemConfig(), prefix="work", fields=("load",),
                                    actions=("idle", "write"), proposals=("write",), context=())
        state = model.bank.annotate(State([2.]))
        policy = NodeDecisionPolicy(("ready",), ("write",))
        action = InternalAction("write", (object(),), (1.,))
        policy = policy.updated(PairedOutcome(policy.choose([action]), 0, .1))
        direct = policy.choose([action])
        self.assertTrue(direct.preferred)
        value = SuccessorValue(model.fields, capacity=2, seed=0)
        before = dict(load=1.)

        def plan(value, mode="live", mask=False):
            frame = model.frame(state)
            if mask:
                frame.imagine = lambda before, kinds: dict.fromkeys(kinds, before)
            selected, pair = value.plan(frame, before, policy, direct, reference="idle",
                                        mode=mode, min_pairs=1)
            return selected, pair, frame.lookahead

        self.assertEqual(plan(value)[:2], (direct, None))
        for kind, load in (("idle", 1.), ("write", 2.)):
            frame = model.frame(state)
            frame.begin(before, action=kind, proposal="write", review=False, shadow=False,
                        expected=0., reason="trial", context={})
            frame.finish(dict(load=load))
            model.advance(frame)
        frozen = pickle.dumps(model)
        chosen, issued, trace = plan(value)
        self.assertEqual(chosen, direct)
        self.assertNotEqual(trace["predictions"]["write"], trace["predictions"]["idle"])
        outcome = PairedOutcome(chosen, 4, 0)
        fitted = value.updated(issued, outcome)
        self.assertEqual(value.count, 0)
        with self.assertRaises(ValueError):
            fitted.updated(issued, outcome)
        self.assertFalse(plan(fitted)[0].preferred)
        advisory, _, trace = plan(fitted, mode="shadow")
        self.assertEqual((advisory, trace["planned"]), (direct, "idle"))
        self.assertEqual(plan(fitted, mask=True)[:2], (direct, None))
        left, right = issued.reference, issued.alternative
        q = fitted.model.q_values
        self.assertAlmostEqual(q(State(left + right))[0], -q(State(right + left))[0])
        self.assertEqual(q(State(right + right))[0], 0.)
        self.assertEqual(frozen, pickle.dumps(model))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            RetentionConfig(lookahead=True)


class PoolLookaheadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = warm_source()
        model = pool_transitions(_bank(), SystemConfig(), lookahead=True)
        run("parity", 2001, cls.source, "off", model, evaluate=False)
        assert all(model.action_counts.values())
        cls.saved = pickle.dumps(model)

    def test_same_actions_in_shadow_and_unchanged_budget(self):
        reports = []
        for mode in ("off", "shadow"):
            model = pickle.loads(self.saved)
            report, values, trace = run("parity", 5006, self.source, mode, model)
            reports.append((trace, report["actions"], [w["candidates"] for w in report["windows"]]))
        self.assertEqual(*reports)
        self.assertEqual([value.count for value in values], [5, 1])
        for window in report["windows"]:
            for key in ("root", "review"):
                if key not in window:
                    continue
                event = window[key]
                if event["action"] == "skip":
                    self.assertNotIn("lookahead", event)
                    continue
                predictions = event["lookahead"]["predictions"]
                actions = {"keep", "swap"} if key == "review" else {"keep", "swap", "defer"}
                self.assertEqual(set(predictions), actions)
                self.assertEqual(predictions[event["action"]], event["prediction"])

    def test_rejected_review_and_retry_use_the_frozen_forecasts_once(self):
        model = pickle.loads(self.saved)
        m = controller("parity", "live", defer=True, source=self.source, lookahead="live")
        rules = m.rules
        state = model.bank.annotate(State([0.]))
        samples = stream("parity", 5006)
        for i, (rows, ctx, actual) in enumerate(islice(samples, 30), 1):
            _issue(m, rows, ctx, learn=True)
            if i == 30:
                old = rules.retention
                self.assertEqual(old.active.reason, "keep")
                self.assertEqual((old.successor.count, old.review_successor.count), (2, 0))
                restored = pickle.loads(pickle.dumps((rules, model)))
                with patch.object(old.review_successor, "updated", side_effect=RuntimeError("stop")):
                    with self.assertRaisesRegex(RuntimeError, "stop"):
                        rules.settle(ctx, actual, internal_frame=model.frame(state))
                self.assertIs(rules.retention, old)
                self.assertIsNotNone(rules.pending[0].retention_preview.pending)
            frame = model.frame(state)
            rules.settle(ctx, actual, internal_frame=frame)
            event = model.advance(frame)
            if i == 22:
                root = event["lookahead"]
                self.assertEqual(event["action"], "defer")
            if i == 23:
                review = event["lookahead"]
                self.assertEqual(event["action"], "keep")
        other, other_model = restored
        other_frame = other_model.frame(state)
        other.settle(ctx, actual, internal_frame=other_frame)
        other_model.advance(other_frame)
        rt = rules.retention
        self.assertEqual((rt.last.gain, rt.last_review.gain), (0, 1))
        for key, trace, kind, gain in (("successor", root, "defer", 0),
                                       ("review_successor", review, "swap", 1)):
            head = getattr(rt, key)
            self.assertEqual(head.history, getattr(other.retention, key).history)
            pair, residual = head.history[-1]
            self.assertEqual(pair.alternative, tuple(trace["predictions"][kind].values()))
            self.assertEqual(pair.reference, tuple(trace["predictions"]["keep"].values()))
            self.assertEqual(residual, gain - trace["priors"][kind])
        self.assertEqual((rt.successor.count, rt.review_successor.count), (3, 1))
        target = controller("parity", "live", source=rt, defer=True, lookahead="shadow")
        self.assertIs(target.rules.retention.successor, rt.successor)
        self.assertIsNone(target.rules.retention.active)
        target.rules.reuse_retention_policy(self.source)
        self.assertEqual(target.rules.retention.successor.count, 0)
        self.assertEqual(target.rules.retention.review_successor.count, 0)

    def test_shadow_execution_and_exploration_cannot_be_overridden(self):
        for mode, exploration in (("shadow", 0.), ("live", 1.)):
            m = controller("parity", mode, source=self.source, defer=True,
                           exploration=exploration, lookahead="live")
            model = pickle.loads(self.saved)
            before = model.count
            for rows, ctx, actual in islice(stream("parity", 2001), 14):
                _issue(m, rows, ctx, learn=True)
                frame = model.frame(model.bank.annotate(State([0.])))
                m.rules.settle(ctx, actual, internal_frame=frame)
                event = model.advance(frame)
                if event:
                    self.assertEqual(event["action"], "skip")
                    self.assertNotIn("lookahead", event)
            self.assertEqual(model.count, before)
            self.assertEqual(m.rules.retention.successor.count, 0)

    def test_host_reads_all_alternatives_after_execution_and_replays_them(self):
        host = build_host(self.source, lookahead="live")
        model = host.internal_transitions
        report = trace_host(host, 207)
        self.assertEqual(sum(model.action_counts.values()), report["summary"]["trained"])
        self.assertGreater(host.planner.stage_recall.rules.retention.successor.count, 0)
        changes = []
        for event in report["events"]:
            if event["action"] == "skip":
                self.assertNotIn("lookahead", event)
                continue
            plan = event["lookahead"]
            self.assertEqual(plan["planned"], event["action"])
            if plan["direct"] != event["action"]:
                changes.append((plan["direct"], event["action"]))
            self.assertEqual(plan["predictions"][event["action"]], event["prediction"])
            inputs = event["next_action_inputs"]
            for k, prediction in plan["predictions"].items():
                prefix = "internal.rule.lookahead." + k + "."
                self.assertEqual(inputs[prefix + "score"], plan["scores"][k])
                self.assertEqual(inputs[prefix + "new_present"], prediction["new_present"])
        self.assertIn(("keep", "swap"), changes)
        host.reset_run_state()
        self.assertFalse(any(model.action_counts.values()))
