"""Request-local operators compete for work using persistent, stable addresses."""
from dataclasses import FrozenInstanceError
import pickle
import unittest

from core.arch import AdaptiveRuntime, ProvenanceLog, TransitionState
from core.arch.adaptive_runtime import RuntimeBinding, _BindingPolicy
from core.arch.transition_kernel import FunctionTransition, TransitionResult, TransitionSpec


def _write(state, **values):
    return TransitionResult(True, state.with_values(values), outputs=values)


def _op(name, fn, *, inputs=(), outputs=("output",), version=1):
    return FunctionTransition(TransitionSpec(
        name, inputs=inputs, outputs=outputs, version=version), fn)


class RuntimeBindingTests(unittest.TestCase):
    def test_rebind_from_new_state_record_real_source_and_charge_once_per_call(self):
        model = AdaptiveRuntime(budget=2, cost=.125)
        state = TransitionState({"x": 4, "output": 0})
        log = ProvenanceLog("binding")
        seen = []

        def provider(view):
            seen.append(dict(view.values))
            yield RuntimeBinding(_op("hidden", self.fail, inputs=("missing",)), initial=True)
            if "partial" not in view.values:
                yield RuntimeBinding(_op("read", lambda s: _write(s, partial=s.values["x"] + 1),
                                         inputs=("x",), outputs=("partial",), version=2),
                                     ("item", 3), initial=True)
            yield RuntimeBinding(_op("finish", lambda s: _write(s, output=s.values["partial"] * 3),
                                     inputs=("partial",), version=7), (("slot", 1),), initial=True)

        run = model.issue(state, bindings=provider)
        self.assertEqual(seen, [{"x": 4, "output": 0}, {"x": 4, "output": 0, "partial": 5}])
        self.assertEqual(run.output, 15)
        self.assertNotIn("partial", state.values)
        self.assertEqual([s.action.kind for s in run.trace.steps], ["call", "call", "stop"])
        self.assertEqual([s.action.objects for s in run.trace.steps],
                         [("read", 2, "item", 3), ("finish", 7, ("slot", 1)), ()])
        self.assertEqual([o.kind for o in run.trace.steps[0].options], ["stop", "call"])
        self.assertEqual(run.trace.cost, .25)
        # The provider and lambdas are local and cannot be pickled.
        pickle.dumps(model)
        batch = log.collect(0)
        rows = model.settle(run, 1., provenance=batch)
        log.commit(batch)
        self.assertEqual([r.state.info["binding"] for r in rows],
                         [s.action.objects for s in run.trace.steps])
        self.assertEqual([r.signal.dopamine for r in rows], [-.125, -.125, 1.])
        a, b, stop = log.events(0)
        self.assertEqual((a.work, b.work, stop.work), (1, 1, 0))
        self.assertEqual((a.version, b.version), (2, 7))
        self.assertEqual(a.details["sources"], [["read", 2]])
        self.assertEqual(b.details["sources"], [["finish", 7]])
        self.assertEqual(b.parents, (a.ref,))
        # A dynamic source has no entry in the static operation registry.
        batch = log.collect(1)
        model.settle(model.issue(state, bindings=provider), 1., provenance=batch)
        log.commit(batch)
        self.assertEqual(log.events(1)[0].reads, ((0, 1),))
        self.assertEqual(model.operations, {})
        pickle.dumps(model)

    def test_estimates_beat_initial_and_do_not_keep_the_original_implementation(self):
        model = AdaptiveRuntime(budget=1, exploration=1., seed=42)
        state = TransitionState({"output": 0})
        executed = []

        def bindings(value):
            def offer(key, result, initial):
                def call(s):
                    executed.append(key)
                    return _write(s, output=result)
                return RuntimeBinding(_op("look", call), (key,), initial)
            return lambda _: (offer("first", -1, True), offer("second", value, False))

        for i in range(3):
            run = model.issue(state, bindings=bindings(1))
            if i == 0:
                self.assertEqual(executed, ["first"])
                self.assertEqual(run.trace.steps[0].reason, "initial")
            model.settle(run, float(run.output == 1))
        self.assertCountEqual(executed, ["first", "second"])
        before = pickle.dumps(model)
        run = model.issue(state, bindings=bindings(73), learn=False)
        self.assertEqual(run.output, 73)
        self.assertEqual(run.trace.steps[0].reason, "greedy")
        self.assertEqual(run.trace.steps[0].action.objects, ("look", 1, "second"))
        self.assertEqual(executed[-1], "second")
        self.assertEqual(pickle.dumps(model), before)

    def test_plan_priority_no_initial_hint_and_dynamic_only_answer(self):
        model = AdaptiveRuntime(budget=1)
        state = TransitionState({"output": 9})
        never = _op("unused", self.fail)
        a = model.issue(state, learn=False, plan=lambda: 21,
                        bindings=lambda _: [RuntimeBinding(never, initial=True)])
        self.assertEqual(a.output, 21)
        b = model.issue(state, learn=False, bindings=lambda _: [RuntimeBinding(never)])
        self.assertEqual(b.trace.steps[0].action.kind, "stop")
        answer = _op("answer", lambda s: _write(s, output=47))
        c = model.issue(TransitionState(), learn=False, bindings=lambda _: [RuntimeBinding(answer)])
        self.assertEqual(c.output, 47)

    def test_provider_and_failed_operation_cannot_publish_writes_or_leave_pending_work(self):
        model = AdaptiveRuntime(budget=2)
        state = TransitionState({"output": 0}, artifacts={"list": [1]})
        before = pickle.dumps(model)

        def fail(s):
            s.artifacts["list"].append(4)
            return TransitionResult(False, s.with_values({"output": 88}), reason="failed")

        def offer(view):
            view.values["output"] = 90
            view.artifacts["list"].append(3)
            yield RuntimeBinding(_op("fail", fail), initial=True)

        run = model.issue(state, bindings=offer)
        self.assertEqual(run.output, 0)
        self.assertEqual(run.state.artifacts["list"], [1])
        self.assertEqual(len(run.trace.steps), 2)  # An address can be selected only once.
        self.assertEqual(run.trace.cost, model.policy.cost)
        self.assertFalse(run.trace.steps[0].result[0])
        model.cancel(run)
        self.assertEqual(pickle.dumps(model), before)

        def broken(view):
            if "temp" in view.values:
                raise RuntimeError("binding failed")
            yield RuntimeBinding(_op("write", lambda s: _write(s, temp=12)), initial=True)

        with self.assertRaisesRegex(RuntimeError, "binding failed"):
            model.issue(state, bindings=broken)
        self.assertEqual(pickle.dumps(model), before)

    def test_reject_unstable_handles_reserved_names_and_duplicate_choices(self):
        op = _op("offer", self.fail)
        for objects in ([], ([],), (object(),), (lambda: None,), (float("nan"),), (("x", {}),)):
            with self.assertRaises(ValueError):
                RuntimeBinding(op, objects)
        with self.assertRaises(ValueError):
            RuntimeBinding(op, initial=1)
        bound = RuntimeBinding(op)
        with self.assertRaises(FrozenInstanceError):
            bound.initial = True
        model = AdaptiveRuntime((_op("fixed", self.fail),))
        self.assertEqual(model.policy.actions, ("stop", "plan", "emit", "learn", "apply", "fixed", "call"))
        state = TransitionState({"output": 0})
        for name in model.policy.actions:
            with self.assertRaises(ValueError):
                model.issue(state, bindings=lambda _: [RuntimeBinding(_op(name, self.fail))])
        with self.assertRaises(ValueError):
            model.issue(state, bindings=lambda _: [bound, bound])
        for invalid in ([], lambda _: (op,)):
            with self.assertRaises(TypeError):
                model.issue(state, bindings=invalid)
        self.assertIsNone(model.pending)
        self.assertEqual(model.policy.count, 0)

    def test_old_policy_layout_still_operates_without_dynamic_requests(self):
        model = AdaptiveRuntime()
        model.policy = _BindingPolicy(model.policy.kinds[:-1])
        old = pickle.loads(pickle.dumps(model))
        state = TransitionState({"output": 2})
        old.settle(old.issue(state), 1.)
        self.assertEqual(old.issue(state, learn=False).output, 2)
        with self.assertRaisesRegex(ValueError, "no dynamic operation slot"):
            old.issue(state, bindings=lambda _: ())
