"""Attention records are causal, optional and part of the settled decision stream."""
from copy import copy, deepcopy
import pickle
from random import Random
import unittest

from core.arch import (AdaptiveRuntime, AttentionConfig, FunctionTransition, Node, NodeBank,
                       ProvenanceLog, RuntimeBinding, SystemConfig, TransitionResult,
                       TransitionSpec, TransitionState, build_reference_system)
from tests.test_node_reasoning_loop import Echo


class RuntimeAttentionTests(unittest.TestCase):
    def test_frozen_shallow_copy_keeps_training_history_isolated(self):
        model = AdaptiveRuntime(attention=AttentionConfig(feedback=True))
        state = TransitionState({"x": 1, "output": -1})
        model.settle(model.issue(state), 0.)
        before = pickle.dumps(model)
        scratch = copy(model.signals)
        first = model.issue(state.with_values({"x": 9}), learn=False, scratch=scratch)
        self.assertEqual(first.attention[0]["native"][0]["delta"], 8)
        probe = state.with_values({"x": 4})
        local = model.issue(probe, learn=False, scratch=scratch)
        self.assertEqual(local.attention[0]["native"][0]["delta"], -5)
        self.assertEqual(pickle.dumps(model), before)
        original = model.issue(probe, learn=False)
        self.assertEqual(original.attention[0]["native"][0]["delta"], 3)

    def test_cancel_retry_frozen_and_old_checkpoint(self):
        model = AdaptiveRuntime(attention=AttentionConfig(feedback=True))
        state = TransitionState({"x": 2, "output": -1})
        before = pickle.dumps(model)
        run = model.issue(state, predictions={"x": -3})
        self.assertEqual(run.attention[0]["native"][0]["residual"], 5)
        with self.assertRaises(ValueError):
            model.settle(run, float("nan"))
        with self.assertRaises(ValueError):
            model.issue(state, learn=False, scratch=model.signals)
        model.cancel(run)
        self.assertEqual(before, pickle.dumps(model))
        scratch = deepcopy(model.signals)
        model.issue(state, learn=False, start=True, scratch=scratch)
        changed = model.issue(state.with_values({"x": 3}), learn=False, scratch=scratch)
        self.assertEqual(changed.attention[0]["native"][0]["delta"], 1)
        self.assertEqual(before, pickle.dumps(model))

        run = model.issue(state, predictions={"x": 0})
        run.attention[0]["native"][0]["value"] = 9
        row, = model.settle(run, 1.)
        self.assertEqual(row.state.info["attention"]["native"][0]["value"], 2)
        with self.assertRaises(ValueError):
            model.settle(run, 1.)
        plain = AdaptiveRuntime()
        self.assertNotIn("attention", vars(plain))
        self.assertEqual(plain.issue(state, learn=False).attention, ())
        with self.assertRaises(TypeError):
            AdaptiveRuntime(attention=True)
        for kw in (dict(width=0), dict(capacity=True), dict(feedback=1)):
            with self.assertRaises(ValueError):
                AttentionConfig(**kw)

    def test_previous_step_and_settled_feedback_become_internal_inputs_only_when_enabled(self):
        def provide(view):
            def read(state):
                return TransitionResult(True, state.with_values({"output": 6}))
            spec = TransitionSpec("read", inputs=("x",), outputs=("output",))
            yield RuntimeBinding(FunctionTransition(spec, read), ("item",), initial=True)

        for enabled in (False, True):
            model = AdaptiveRuntime(budget=1, attention=AttentionConfig(feedback=enabled))
            state = TransitionState({"x": 3, "output": -1})
            run = model.issue(state, bindings=provide, predictions={"x": 3})
            row, stop = model.settle(run, 1., reference_utility=.25)
            self.assertNotIn("outcome", run.attention[-1])
            self.assertNotIn("outcome", row.state.info["attention"])
            self.assertAlmostEqual(stop.state.info["attention"]["outcome"]["paired_gain"], .7)
            self.assertFalse(run.attention[0]["native"])
            self.assertEqual(row.state.info["attention"]["declared_inputs"], ("x",))
            self.assertEqual(stop.state.info["attention"]["sources"], {"output": 0})
            self.assertEqual(sum(r.signal.done for r in (row, stop)), 1)
            def read(state):
                return model.policy.bank.input_values(state)
            self.assertNotIn("runtime.attention.steps", read(row.state))
            self.assertNotIn("runtime.attention.previous.calls", read(row.next_state))
            next_run = model.issue(state.with_values({"x": 4}), bindings=provide)
            nxt = model.settle(next_run, 1.)[0]
            if enabled:
                self.assertEqual(read(row.state)["runtime.attention.surprise"], 0.)
                self.assertEqual(read(row.next_state)["runtime.attention.steps"], 1.)
                self.assertEqual(read(nxt.state)["runtime.attention.previous.calls"], 1.)
                self.assertNotIn("runtime.attention.surprise", read(nxt.state))
                self.assertEqual(read(nxt.state)["runtime.attention.change"], 1.)
            else:
                self.assertFalse(any(k.startswith("runtime.attention.") for k in read(nxt.state)))
            self.assertNotIn("runtime.attention.change", model._previous.inputs)

    def test_missing_operand_and_untaken_branch_have_no_fictitious_reads(self):
        model = AdaptiveRuntime(budget=1, attention=AttentionConfig())
        term = ("select", ("node", "flag"), ("node", "visible"), ("node", "absent"))
        model.expressions = (term,)
        model.policy.history = ((("apply", (term,), None), {}, 1., (0, 0)),)
        for flag in (True, False):
            run = model.issue(TransitionState({"output": -1, "flag": flag, "visible": 4}), learn=False)
            event = run.attention[0]
            self.assertEqual({e["name"] for e in event["learned"]}, {"flag", "visible", "absent"})
            self.assertEqual(event["applied_reads"], ["flag", "visible"] if flag else ["flag"])
            self.assertEqual(event["missing"], [] if flag else ["absent"])
            self.assertEqual(event["success"], flag)
            self.assertEqual(run.output, 4 if flag else -1)

    def test_installed_expression_and_condition_checks_link_to_their_actual_study(self):
        model = AdaptiveRuntime(seed=101, cost=.03, attention=AttentionConfig())
        log = ProvenanceLog("attention")
        rng = Random(1_000_101)
        checked = used = False
        for i in range(80):
            data = dict(output=0, **{f"x{j}": v for j, v in enumerate(rng.sample(range(2, 70), 24))})
            run = model.issue(TransitionState(data))
            target = data["x0"] + data["x1"]
            batch = log.collect(i)
            rows = model.settle(run, float(run.output == target), observation=target, provenance=batch)
            log.commit(batch)
            outcome = rows[-1].state.info["attention"]["outcome"]
            self.assertEqual(outcome["observed"], target)
            self.assertIsNone(outcome["paired_gain"])
            for op, row in zip(log.events(i), rows, strict=True):
                event = op.details["attention"]
                self.assertEqual(event["choice"], row.state.info["attention"]["choice"])
                if op.kind == "apply" and op.status == "executed":
                    study = next(log.get(p) for p in op.parents if p.fact.index == 20)
                    self.assertEqual(study.details["candidate"], op.details["objects"][0])
                    self.assertEqual(study.kind, "learn")
                    self.assertEqual(event["applied_reads"], ["x0", "x1"])
                    used = True
                if event["checks"]:
                    candidates = [log.get(p).details.get("candidate") for p in op.parents]
                    for check in event["checks"]:
                        self.assertIn(check["term"], candidates)
                    checked = True
        self.assertTrue(used and checked)
        restored = ProvenanceLog.restore(log.dump(), stop=80)
        self.assertEqual(log.events(22), restored.events(22))
        model.forget_expressions()
        model.forget_policy()
        self.assertFalse(model._rule_sources)

    def test_action_observes_only_previous_fitted_prediction_and_never_crosses_episode(self):
        config = SystemConfig(max_episode_steps=8, horizon=1, experience_tree=True, provenance="att")
        bank = NodeBank([Node(41, "pair", "observed", 0, 2, True)])
        host = build_reference_system(Echo, config, node_bank=bank)
        model = AdaptiveRuntime(exploration=0., attention=AttentionConfig(feedback=True))
        host.enable_action_decisions(model)
        warmup = host.collect_round(32)
        for row in warmup:
            for nomination in row.info["action_decision"]["attention"]["nominations"]:
                self.assertIsNone(nomination["residual"])
        host.fit(warmup)
        rows = host.collect_round(32)
        tree = host.experience_tree
        seen = 0
        for row in rows:
            fact = row.info["fact_ref"]
            record = tree.provenance.get(fact.op("runtime", 0))
            native = record.details["attention"]["native"]
            if not row.step:
                self.assertFalse(native)
                self.assertNotIn("runtime.attention.surprise", record.details["inputs"])
            for n in native:
                if n["name"] == "x0":
                    self.assertEqual(n["residual"], row.obs[0] - tree.frames[fact.index - 1].prediction[0])
                    seen += 1
        self.assertGreater(seen, 0)
        before = pickle.dumps(model)
        first = host.evaluate(4, details=True)
        second = host.evaluate(4, details=True)
        self.assertEqual(first["action_decision"], second["action_decision"])
        self.assertEqual(before, pickle.dumps(model))
