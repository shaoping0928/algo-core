"""A learning decision can change the next choice without prescribing a workflow."""
import pickle
from random import Random
import unittest
from unittest.mock import patch

from core.arch import AdaptiveRuntime, ProvenanceLog, TransitionState


class AdaptiveRuntimeTests(unittest.TestCase):
    def test_no_forced_study_even_after_enough_examples(self):
        model = AdaptiveRuntime(exploration=0.)
        for i in range(32):
            state = TransitionState({"x": i, "y": i + 2, "output": 0})
            run = model.issue(state)
            self.assertEqual([s.action.kind for s in run.trace.steps], ["stop"])
            model.settle(run, 0., observation=2*i+2)
        self.assertIn(("output",), [o.objects for o in run.trace.steps[0].options])
        self.assertEqual(model.expressions, ())

    def test_no_leak_on_cancel_invalid_feedback_deferred_bank_or_frozen_issue(self):
        model = AdaptiveRuntime(seed=101)
        state = TransitionState({"a": 5, "output": 0})
        saved = pickle.dumps(model)
        run = model.issue(state)
        self.assertNotIn("a", model.policy.bank.input_ids)
        frozen = model.issue(state.with_values({"b": 7}), learn=False)
        with self.assertRaises(ValueError):
            model.settle(frozen, 2.)
        with self.assertRaises(ValueError):
            model.settle(run, float("nan"))
        model.cancel(run)
        self.assertEqual(pickle.dumps(model), saved)
        run = model.issue(state)
        rows = model.settle(run, 1.)
        self.assertIn("a", model.policy.bank.input_ids)
        self.assertNotIn("b", model.policy.bank.input_ids)
        self.assertEqual(model.policy.bank.input_values(rows[0].state)["a"], 5)
        with self.assertRaises(ValueError):
            model.settle(run, 1.)

    def test_prior_facts_create_new_callable_with_no_prescribed_operands(self):
        model = AdaptiveRuntime(seed=101, cost=.03)
        rng = Random(1_000_101)
        log = ProvenanceLog("study")
        found = used = False
        for i in range(64):
            x, y, z = rng.sample(range(2, 70), 3)
            state = TransitionState({"x0": x, "x1": y, "x2": z, "output": 0})
            run = model.issue(state)
            actual = x * (y + z)
            batch = log.collect(i)
            rows = model.settle(run, float(actual == run.output), observation=actual, provenance=batch)
            log.commit(batch)
            self.assertEqual(sum(row.signal.done for row in rows), 1)
            self.assertAlmostEqual(sum(row.signal.dopamine for row in rows),
                                   float(actual == run.output) - run.trace.cost)
            for event in log.events(i):
                if event.kind == "learn" and event.details["objects"] == ["output"]:
                    self.assertLessEqual(event.details["samples"], i)
                    self.assertTrue(all(stop <= i for start, stop in event.reads))
                    if event.details["candidate"] and not found:
                        self.assertEqual(len(event.reads), event.details["samples"])
                        found = True
                if event.kind == "apply" and event.details["output_after"] == actual:
                    self.assertTrue(found)
                    used = True
        self.assertTrue(found and used)
        before = pickle.dumps(model)
        with patch("core.arch.adaptive_runtime.induce", side_effect=AssertionError("fit on test")):
            run = model.issue(TransitionState({"x0": 100, "x1": 200, "x2": 300, "output": 0}),
                              learn=False)
        self.assertEqual(run.output, 50000)
        self.assertEqual(pickle.dumps(model), before)

    def test_only_observed_binding_can_confirm_a_decision_rule(self):
        model = AdaptiveRuntime(seed=101, budget=3, cost=.03)
        rng = Random(1_000_101)
        log = ProvenanceLog("choices", capacity=512)
        born = confirmed = meta = False
        for i in range(256):
            x, y, z = rng.sample(range(2, 70), 3)
            state = TransitionState({"a": x, "b": y, "c": z}, artifacts={"actions": (0, 1)})
            before = dict(model.conditions)
            run = model.issue(state, plan=lambda: 0)
            self.assertLessEqual(sum(s.action.kind == "plan" for s in run.trace.steps), 1)
            batch = log.collect(i)
            rows = model.settle(run, float(run.output == int(x < y)), provenance=batch)
            log.commit(batch)
            for row, step in zip(rows, run.trace.steps):
                self.assertEqual(row.state.info["binding"], step.action.objects)
                if step.action.kind == "learn":
                    record = log.get(batch.fact.op("runtime", row.step))
                    parents = [p for p in record.parents if p.fact.index < i]
                    self.assertEqual(record.details["samples"], len(parents))
                    self.assertTrue(all(log.get(p) for p in parents))
                    meta |= step.action.objects[1][0] == "learn"
            for pair, gains in model.conditions.items():
                if pair not in before:
                    self.assertFalse(gains)
                    born = True
                elif gains != before[pair]:
                    self.assertIn(pair[0][0], [s.action.kind for s in run.trace.steps])
                    confirmed = True
        self.assertTrue(born and confirmed and meta)
        self.assertFalse(model.expressions)  # no label was ever supplied
        unseen = TransitionState({"a": 113, "b": 121, "c": 104}, artifacts={"actions": (0, 1)})
        full = model.issue(unseen, plan=lambda: 0, learn=False)
        self.assertTrue(any(o.rule for o in full.trace.steps[0].options))
        self.assertEqual(full.output, 1)
        model.conditions.clear()
        self.assertEqual(model.issue(unseen, plan=lambda: 0, learn=False).output, 0)

    def test_invalid_requests_cannot_consume_training_feedback(self):
        model = AdaptiveRuntime()
        for state in (TransitionState(), TransitionState({"runtime.last": 7, "output": 0}),
                      TransitionState({}, artifacts={"actions": (0, 0)})):
            with self.assertRaises(ValueError):
                model.issue(state)
        with self.assertRaisesRegex(RuntimeError, "plan failed"):
            model.issue(TransitionState(), plan=lambda: self._broken_plan())
        self.assertIsNone(model.pending)
        self.assertEqual(model.policy.count, 0)

    @staticmethod
    def _broken_plan():
        raise RuntimeError("plan failed")
