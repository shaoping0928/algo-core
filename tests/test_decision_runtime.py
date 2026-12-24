"""Core contracts shared by prediction, memory and external control providers."""
import pickle
import unittest

from core.arch import (DecisionRuntime, FunctionTransition, RoutineLibrary, TransitionOperatorConfig,
                       TransitionResult, TransitionSpec, TransitionState)
from core.arch.provenance import OperationRecord, ProvenanceLog
from probes import decision_runtime_learning as learning


def _op(name, apply, inputs=(), outputs=()):
    return FunctionTransition(TransitionSpec(name, inputs=inputs, outputs=outputs), apply)


def _increment(state):
    return TransitionResult(True, state.with_values({"output": state.values["output"] + 1}))


class RuntimeTests(unittest.TestCase):
    def test_only_eligible_chosen_work_runs_and_missing_is_not_known_zero(self):
        def unavailable(state):
            self.fail("unselected provider invoked")

        calls = []

        def reveal(state):
            calls.append(state.metadata["runtime.status"])
            return TransitionResult(True, state.with_values({"bit": 0, "output": 5}))

        model = DecisionRuntime(("bit",), [_op("reveal", reveal, ("source",)),
                                           _op("premature", unavailable, ("bit",)),
                                           _op("expensive", unavailable)],
                                budget=2, cost=.125, work={"reveal": 2, "expensive": 3})
        state = TransitionState({"output": 4}, artifacts={"source": "local"})
        self.assertEqual(model.issue(state, learn=False).trace.steps[0].reason, "unseen")
        self.assertFalse(calls)
        run = model.issue(state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["remaining"], 2)
        self.assertNotIn("runtime.status", run.state.metadata)
        a, b = run.trace.steps
        self.assertEqual([o.kind for o in a.options], ["stop", "reveal"])
        self.assertEqual(a.action.readings[:2], (0., 0.))
        self.assertEqual(b.action.readings[:2], (0., 1.))
        self.assertEqual(b.reason, "budget")
        log = ProvenanceLog("stream")
        batch = log.collect(0)
        first, final = model.settle(run, .8, provenance=batch)
        log.commit(batch)
        self.assertEqual(first.signal.dopamine, -.25)
        self.assertFalse(first.signal.done)
        self.assertEqual(final.signal.dopamine, .8)
        self.assertTrue(final.signal.done)
        values = model.policy.bank.input_values
        self.assertEqual(values(first.state)["runtime.output"], 4.)
        self.assertEqual(values(first.next_state)["runtime.output"], 5.)
        self.assertEqual(values(final.state)["runtime.cost"], .25)
        receipt, stop = log.events(0)
        self.assertEqual(receipt.work, 2)
        self.assertNotIn("utility", receipt.details)
        self.assertEqual(stop.parents, (receipt.ref,))
        self.assertEqual(stop.details["utility"], .8)
        self.assertEqual(stop.details["inputs"]["runtime.output"], 5.)

    def test_repeatable_work_is_bounded_even_on_failure(self):
        seen = []

        def fail(state):
            seen.append(state.metadata["runtime.status"])
            state.artifacts["box"].append(17)
            return TransitionResult(False, state.with_values({"output": 99}), reason="miss")

        state = TransitionState({"output": "base"}, artifacts={"box": []})
        model = DecisionRuntime((), [_op("fail", fail)], budget=2, repeatable=("fail",))
        run = model.issue(state)
        self.assertEqual([s.action.kind for s in run.trace.steps], ["fail", "fail", "stop"])
        self.assertEqual(seen[-1]["previous"], "fail")
        self.assertFalse(seen[-1]["success"])
        self.assertEqual(seen[-1]["remaining"], 1)
        self.assertEqual(run.output, "base")
        self.assertFalse(state.artifacts["box"])
        self.assertFalse(run.state.artifacts["box"])
        self.assertEqual(run.trace.cost, .1)
        model.cancel(run)

    def test_cancellation_and_evaluation_do_not_publish_or_replace_pending(self):
        model = DecisionRuntime((), [_op("increment", _increment)], budget=1, feedback=True)
        state = TransitionState({"output": 0})
        before = pickle.dumps(model)
        run = model.issue(state)
        with self.assertRaises(RuntimeError):
            model.issue(state)
        other = model.issue(state, learn=False)
        with self.assertRaises(ValueError):
            model.settle(other, 1.)
        self.assertIs(model.pending, run)
        log = ProvenanceLog("test")
        batch = log.collect(0)
        with self.assertRaises(ValueError):
            model.settle(run, float("nan"), provenance=batch)
        with self.assertRaises(ValueError):
            model.settle(run, 1., reference_utility=float("inf"))
        self.assertFalse(batch.operations)
        batch.add(OperationRecord(batch.fact.op("runtime", 0), "preexisting"))
        with self.assertRaises(ValueError):
            model.settle(run, 1., provenance=batch)
        model.cancel(run)
        self.assertEqual(pickle.dumps(model), before)
        with self.assertRaises(ValueError):
            model.settle(run, 1.)

    def test_retention_is_staged_and_previous_feedback_has_a_real_source(self):
        def write(state):
            return TransitionResult(True, state.with_artifacts({"item": [7], "temp": 2}))

        model = DecisionRuntime(("runtime.feedback.utility",), [_op("write", write)],
                                retain=("item",), budget=1, feedback=True)
        state = TransitionState({"x": 3, "output": (2, 4)})
        first = model.issue(state)
        self.assertNotIn("runtime.feedback", first.state.artifacts)
        self.assertEqual(first.trace.steps[0].action.readings[:2], (0., 0.))
        first.state.artifacts["item"].append(0)
        first.state.values["x"] = -1
        self.assertFalse(model.issue(state, learn=False).state.artifacts)
        log = ProvenanceLog("memory")
        batch = log.collect(0)
        observation = [9]
        model.settle(first, 0., provenance=batch, observation=observation)
        log.commit(batch)
        observation.clear()
        frozen = model.issue(state, learn=False)
        self.assertEqual(frozen.state.artifacts["item"], [7])
        self.assertNotIn("temp", frozen.state.artifacts)
        prior = frozen.state.artifacts["runtime.feedback"]
        self.assertEqual(prior.inputs["x"], 3)
        self.assertEqual(prior.output, (2, 4))
        self.assertEqual(prior.observation, [9])
        self.assertEqual(frozen.trace.steps[0].action.readings[:2], (0., 1.))
        prior.observation.clear()
        frozen.state.artifacts["item"].clear()
        live = model.issue(state)
        self.assertEqual(live.state.artifacts["runtime.feedback"].observation, [9])
        batch = log.collect(1)
        model.settle(live, 1., provenance=batch)
        log.commit(batch)
        self.assertEqual(log.events(1)[0].reads, ((0, 1),))
        with self.assertRaises(ValueError):
            model.settle(live, 1.)
        for name in ("item", "runtime.feedback"):
            with self.assertRaises(ValueError):
                model.issue(state.with_artifacts({name: 1}))

    def test_no_unmeasured_credit_or_shared_routine_clock(self):
        ops = [_op("a", _increment), _op("b", _increment)]
        library = RoutineLibrary(TransitionOperatorConfig(min_uses=1), portable=("a", "b"))
        model = DecisionRuntime((), ops, budget=2, routines=library)
        state = TransitionState({"output": 0})
        for _ in range(24):
            run = model.issue(state)
            model.settle(run, float(run.output == 2))
        self.assertFalse(library.stats["uses"])
        self.assertEqual(library.step, 24)
        with self.assertRaises(ValueError):
            DecisionRuntime((), ops, budget=2, routines=library)
        run = model.issue(state)
        library.observe(25, (), (), None)
        with self.assertRaises(ValueError):
            model.settle(run, 1.)
        self.assertEqual(model.policy.count, 24)
        model.cancel(run)

    def test_invalid_and_interrupted_runs_do_not_train(self):
        ok = _op("ok", _increment)
        for args in (dict(budget=-1), dict(repeatable=("missing",)), dict(work={"ok": 0}),
                     dict(retain=("runtime.feedback",)), dict(feedback=1)):
            with self.assertRaises(ValueError):
                DecisionRuntime((), [ok], **dict({"budget": 1}, **args))
        for ops in ([ok, ok], [_op("stop", _increment)], [_op("routine", _increment)]):
            with self.assertRaises(ValueError):
                DecisionRuntime((), ops, budget=1)

        def broken(state):
            raise RuntimeError("provider error")

        model = DecisionRuntime((), [_op("broken", broken)], budget=1)
        with self.assertRaises(RuntimeError):
            model.issue(TransitionState({"output": 2}))
        self.assertIsNone(model.pending)
        self.assertIsNone(model.policy.pending)
        self.assertEqual(model.policy.count, 0)

    def test_fit_and_read_are_separate_decisions_on_past_evidence(self):
        model = learning._runtime(101, True, True)
        examples = list(learning._stream(101, 2, ("scale", "offset", "identity")))
        for i, (state, actual) in enumerate(examples):
            run = model.issue(state)
            if i == 0:
                self.assertEqual([o.kind for o in run.trace.steps[0].options], ["stop"])
            else:
                past = run.state.artifacts["runtime.feedback"]
                self.assertEqual(past.observation, examples[i-1][1])
                self.assertEqual(past.inputs, examples[i-1][0].values)
                self.assertEqual(run.trace.steps[0].action.readings[2], past.utility)
            model.settle(run, float(run.output == actual), observation=actual)

    def test_different_sources_learn_different_write_and_reuse_paths(self):
        result = learning.run(seed=10108, warmup=100, groups=30)
        for kind in ("scale", "offset"):
            self.assertEqual(result["paths"][kind + "/1"].most_common(1)[0][0],
                             "fit_" + kind + " > read > stop")
            self.assertEqual(result["paths"][kind + "/2"].most_common(1)[0][0], "read > stop")
        self.assertEqual(result["paths"]["identity/1"].most_common(1)[0][0], "stop")
        self.assertLess(result["totals"]["monitor"]["writes"], result["totals"]["retain"]["writes"])

    def test_composed_call_pays_full_price_and_checks_each_actual_child(self):
        def scale(state):
            special = state.values.get("special")
            if special:
                self.assertEqual(state.metadata["runtime.status"]["remaining"], 1)
            return TransitionResult(True, state.with_values({"output": state.values["output"] * 3}),
                                    metadata={"observed_gain": .5} if special else {})

        ops = [_op("add", _increment), _op("scale", scale)]
        library = RoutineLibrary(TransitionOperatorConfig(window=32, min_uses=2),
                                 portable=("add", "scale"))
        model = DecisionRuntime((), ops, budget=3, seed=101, routines=library,
                                work={"add": 2}, cost=.125)
        state = TransitionState({"output": 1})
        for _ in range(96):
            run = model.issue(state)
            model.settle(run, float(run.output == 6), reference_utility=0.)
        frozen = model.issue(state.with_values({"special": True}), learn=False)
        self.assertEqual(frozen.trace.steps[0].action.kind, "routine")
        self.assertEqual(frozen.trace.steps[0].result[:2], (False, "nonportable child"))
        self.assertEqual(frozen.trace.cost, .375)
        self.assertEqual(frozen.output, 1)
        model.operations["scale"] = _op("scale", scale)
        options = model.issue(state, learn=False).trace.steps[0].options
        self.assertNotIn("routine", [o.kind for o in options])
