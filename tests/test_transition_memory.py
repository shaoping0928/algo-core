import pickle
import unittest

import numpy as np

from core.arch import (
    MemoryContext, MemoryNode, MemoryRuntime, OperationCandidate,
    RecallConfig, SelfObservedOperationPolicy, TransitionMemory,
    build_symbol_world, from_experience_tree,
)
from core.arch.concepts import ConceptGraph
from core.arch.memory_nodes import NodeContext
from core.arch.register_policy import RegisterPolicy


class RegisterControlTests(unittest.TestCase):
    def test_operation_basis_is_frozen_and_updated_only_on_actual_outcomes(self):
        g = ConceptGraph()
        g.roots = [g.add("mul", g.add("input", value=0), g.add("input", value=2))]
        memory = TransitionMemory(RecallConfig(register_control=True, operation_concepts=g), 2)
        g.roots.clear()
        policy = memory.controller
        p = np.full(5, .2)
        for symbol in (1, 2, 3, 1, 2):
            memory.advance(symbol, [1, 0], p)
            _, x = policy._pending
            self.assertEqual(len(x), 7)
            self.assertAlmostEqual(x[-1], x[1]*x[3])
        self.assertGreater(x[-1], 0.)
        self.assertEqual(policy.observations, 4)
        coef = pickle.dumps(policy.coef)
        for symbol in (3, 2, 1):
            memory.advance(symbol, [1, 0], p, observed=False)
        self.assertEqual(policy.observations, 4)
        self.assertEqual(pickle.dumps(policy.coef), coef)

    def test_operation_columns_cannot_access_action_or_unavailable_coordinates(self):
        for op, index in (("action", 1), ("input", 5)):
            g = ConceptGraph()
            g.roots = [g.add(op, value=index)]
            with self.assertRaises(ValueError):
                RegisterPolicy(concepts=g)
            with self.assertRaises(ValueError):
                RecallConfig(operation_concepts=g)

    def test_feedback_changes_the_next_action_and_settles_only_once(self):
        policy = RegisterPolicy()
        args = dict(occupancy=1., similarity=.8, confidence=.1,
                    match=.25, available=True, successors=0.)
        self.assertEqual(policy.choose(**args), "load")
        positive = pickle.loads(pickle.dumps(policy))
        positive.settle(.5, .1)
        self.assertEqual(positive.choose(**args), "load")
        policy.settle(.01, .1)
        policy.settle(.5, .1)
        self.assertEqual(policy.observations, 1)
        self.assertEqual(policy.choose(**args), "keep")
        policy.settle(.01, .1)
        self.assertEqual(policy.choose(**args), "bypass")

    def test_advance_reads_next_edge_and_not_its_predecessor(self):
        mem = TransitionMemory(RecallConfig(register_control=True, neighbors=1), 2)
        p = np.full(6, 1/6)
        for t in (1, 2, 3, 1):
            mem.advance(t, [1, 0], p)
        mem.bank.sync([mem.records[0]])
        mem.controller.coef["advance"][0] = 100.
        mem.advance(2, [1, 0], p)
        self.assertEqual(mem.controller.decision.action, "advance")
        self.assertEqual(mem.bank.summary()["nodes"], [1])
        self.assertEqual(mem.proposals[1].argmax(), 3)

    def test_missing_transition_and_ring_reuse_do_not_splice_trajectories(self):
        mem = TransitionMemory(RecallConfig(register_control=True, capacity=2), 2)
        p = np.full(5, .2)
        for t in (1, 2, 0, 3):
            mem.advance(t, [1, 0], p, valid_target=bool(t))
        mem.bank.sync([mem.records[0]])
        mem.advance(2, [1, 0], p, observed=False)
        self.assertIsNone(mem.controller.decision.advance_score)
        for t in (2, 1, 3, 4):
            mem.advance(t, [1, 0], p)
            self.assertTrue(all(n.active and n.id >= mem.count-2 for n in mem.bank.read()))

    def test_keep_and_bypass_preserve_slots_and_skip_full_search(self):
        from unittest.mock import patch
        mem = TransitionMemory(RecallConfig(register_control=True), 2)
        p = np.full(4, .25)
        for t in (1, 2):
            mem.advance(t, [1, 0], p)
        before = mem.bank.summary()
        mem.controller.coef["keep"][0] = 100.
        with patch("numpy.argsort", side_effect=AssertionError("unexpected search")):
            mem.advance(3, [1, 0], p, observed=False)
            self.assertEqual(mem.controller.decision.action, "keep")
            self.assertGreater(mem.proposals[1, 2], .25)
            for coef in mem.controller.coef.values():
                coef[0] = -100.
            mem.advance(1, [1, 0], p, observed=False)
            self.assertEqual(mem.controller.decision.action, "bypass")
            np.testing.assert_array_equal(mem.proposals[1], p)
        self.assertEqual(mem.bank.loads, before["loads"])
        self.assertEqual(mem.bank.summary()["nodes"], before["nodes"])
        self.assertEqual(mem.bank.active_slots[0].age, 2)

    def test_only_real_labels_update_control(self):
        model = build_symbol_world(list("abcd"), hidden_dim=16)
        cfg = RecallConfig(register_control=True)
        ctx = model.context_stream(cfg)
        for t in (1, 2, 3, 1):
            ctx.observe(t)
        ctrl = ctx.memory.controller
        prev = pickle.dumps((ctrl.coef, ctrl.inverse, ctrl.updates, ctrl.observations))
        ctx.observe(0)
        for t in (1, 2, 4):
            ctx.observe(t, observed=False)
        ctx.observe(3)
        self.assertEqual(prev, pickle.dumps((ctrl.coef, ctrl.inverse, ctrl.updates, ctrl.observations)))
        ctx.observe(1)
        self.assertEqual(ctrl.observations, 4)


class SelfObservedControlTests(unittest.TestCase):
    def test_self_observed_policy_consumes_observation_and_settles_self_supervised(self):
        runtime = MemoryRuntime(2, schema="x")
        nodes = [
            MemoryNode.from_key(
                uid, "record", (1.0, 0.0), {},
                context=MemoryContext(
                    episode=0, step=uid, schema="x",
                    nodes=NodeContext(observed=((0, 0, value),)),
                ),
            )
            for uid, value in ((0, 1.0), (1, -1.0))
        ]
        runtime.execute(OperationCandidate.write(), node=nodes[0])
        runtime.execute(OperationCandidate.write(), node=nodes[1])
        view = runtime.observe(((0, 0, 1.0),), before=(0, 2))
        candidates = (OperationCandidate.read(0), OperationCandidate.read(1))
        policy = SelfObservedOperationPolicy(exploration=0.)
        # Index 10 is the product feature of the selected binding.
        policy.coef["read"][10] = 1.0
        chosen = policy.choose(view, candidates)
        self.assertEqual(chosen, OperationCandidate.read(0))
        self.assertEqual(policy.decision.action, "read")
        before = policy.coef["read"].copy()
        policy.settle(assisted=.8, base=.4)
        self.assertEqual(policy.observations, 1)
        self.assertFalse(np.array_equal(policy.coef["read"], before))
        # The same policy flips when the observed relation flips.
        flipped = runtime.observe(((0, 0, -1.0),), before=(0, 2))
        policy.exploration = 0.
        self.assertEqual(policy.choose(flipped, candidates), OperationCandidate.read(1))

    def test_transition_memory_self_observed_closed_loop(self):
        mem = TransitionMemory(RecallConfig(
            register_control=True, self_observed_control=True,
            capacity=8, neighbors=3,
        ), 2)
        self.assertIsInstance(mem.controller, SelfObservedOperationPolicy)
        p = np.full(5, .2)
        for symbol in (1, 2, 1, 3, 2, 4, 1):
            mem.advance(symbol, [1.0, 0.0], p)
            self.assertIsNotNone(mem.controller.decision)
            self.assertIsInstance(mem.controller.decision.candidate,
                                  OperationCandidate)
            self.assertEqual(mem.runtime.last_outcome.operation.kind,
                             mem.controller.decision.action)
            self.assertIn(mem.controller.decision.action,
                          ("bypass", "load", "keep", "advance"))
        self.assertGreater(mem.controller.observations, 0)
        self.assertTrue(mem.controller.updates)
        # Imaginary steps still use the observation loop but never settle credit.
        before = pickle.dumps((mem.controller.coef, mem.controller.inverse,
                               mem.controller.observations))
        mem.advance(3, [1.0, 0.0], p, observed=False)
        self.assertEqual(before, pickle.dumps((mem.controller.coef,
                                               mem.controller.inverse,
                                               mem.controller.observations)))

    def test_self_observed_config_validation(self):
        with self.assertRaises(ValueError):
            RecallConfig(self_observed_control=True)
        graph = ConceptGraph()
        with self.assertRaises(ValueError):
            RecallConfig(
                register_control=True, self_observed_control=True,
                operation_concepts=graph,
            )


class TransitionMemoryTests(unittest.TestCase):
    def test_credit_settles_exactly_the_previous_forecast(self):
        config = RecallConfig(share=0.01)
        mem = TransitionMemory(config, 2)
        p = np.full(4, .25)
        first = mem.advance(1, [1, 0], p)
        self.assertEqual(mem.count, 0)
        np.testing.assert_allclose(first, p)
        mem.advance(2, [0, 1], p)
        self.assertEqual(mem.records[0].value["next"], 2)
        np.testing.assert_array_equal(mem.records[0].key, [1, 0])
        mem.advance(1, [1, 0], p)
        self.assertEqual(mem.order, 1)
        self.assertGreater(mem.proposals[2, 2], p[2])
        for target in (2, 3):
            branch = pickle.loads(pickle.dumps(mem))
            posterior = branch.weights * branch.proposals[:, target]
            expected = .99 * posterior / posterior.sum() + .01 / 3
            branch.advance(target, [1, 1], p)
            np.testing.assert_allclose(branch.weights, expected)
            self.assertEqual(branch.count, 3)
            self.assertEqual(branch.weights[2] > mem.weights[2], target == 2)

    def test_ordered_context_separates_identical_endings_after_delay(self):
        for cue, target in ((1, 5), (2, 6)):
            mem = TransitionMemory(RecallConfig(), 2)
            for item in [1, 3, 4, 5, 2, 3, 4, 6] + [7] * 80 + [cue, 3, 4]:
                mem.advance(item, [1, 0], np.full(8, 1/8))
            self.assertEqual(mem.order, 3)
            self.assertEqual(mem.proposals[2].argmax(), target)
            self.assertEqual(mem.prediction.argmax(), target)

    def test_overwrite_and_unknown_successors(self):
        mem = TransitionMemory(RecallConfig(capacity=2, neighbors=4), 2)
        for item in (1, 0, 2, 1, 3):
            mem.advance(item, [1, 0], np.full(4, .25), valid_target=item != 0)
        self.assertEqual(mem.count, 3)
        self.assertEqual(len(mem.records), 2)
        self.assertEqual({n.value["next"] for n in mem.bank.read()}, {1, 3})
        self.assertEqual({n.id for n in mem.records}, {1, 2})

    def test_imagined_steps_do_not_create_evidence(self):
        model = build_symbol_world(list("01234"))
        ctx = model.context_stream()
        for symbol in [1, 2, 1, 2, 1]:
            ctx.observe(symbol)
        credit = ctx.memory.weights.copy()
        n = ctx.memory.count
        returned = ctx.predict_probs()
        returned[:] = 0
        self.assertAlmostEqual(ctx.predict_probs().sum(), 1., places=6)
        for symbol in [3, 2, 4]:
            ctx.observe(symbol, observed=False)
        ctx.observe(1)
        np.testing.assert_array_equal(ctx.memory.weights, credit)
        self.assertEqual(ctx.memory.count, n)
        ctx.observe(2)
        self.assertEqual(ctx.memory.count, n + 1)

    def test_recorded_keys_use_pre_transition_context_and_local_time(self):
        model = build_symbol_world(list("01234"), experience_tree=True, hidden_dim=16)
        for symbol in (1, 2, 3, 4, 1):
            model.observe(symbol, record_experience=True)
        tree = model.experience_tree
        np.testing.assert_allclose(tree.frames[1].before, tree.frames[0].after)
        graph = from_experience_tree(tree)
        nodes = [n for n in graph.nodes if n.kind == "frame"]
        self.assertEqual(len(nodes), 4)
        for n in nodes:
            self.assertEqual(n.dim, 16)
            self.assertIs(graph.nearest(n.key, kind="frame"), n)
        model.reset_state()
        for symbol in (3, 2):
            model.observe(symbol, record_experience=True)
        self.assertEqual((tree.frames[-1].episode, tree.frames[-1].step), (1, 0))

    def test_online_and_evaluation_paths_agree_and_leave_live_state_alone(self):
        model = build_symbol_world(list("01234"), propagation="conditional",
                                   experience_tree=True, trace_scale=2.)
        model.fit_stream([1, 2, 3, 1, 2, 4] * 12, epochs=1)
        model.observe(1, record_experience=True)
        saved = model.observe(3, record_experience=True)
        cfg = RecallConfig(capacity=7, neighbors=4)
        ctx = model.context_stream(cfg)
        tokens = [1, 2, 0, 3, 1, 2, 4, 3] * 5
        scores = []
        for i, symbol in enumerate(tokens[:-1]):
            p = ctx.observe(symbol)
            y = tokens[i+1]
            if i >= 5 and y:
                scores.append(-np.log(p[y]))
        metrics = model.evaluate_stream(tokens, warmup=5, recall=cfg)
        self.assertAlmostEqual(metrics["nll"], np.mean(scores), places=5)
        self.assertEqual(metrics["tokens"], len(scores))
        out = model.generate(tokens, recall=cfg, length=10)
        self.assertEqual(out, model.generate(tokens, recall=cfg, length=10))
        self.assertEqual(len(model.experience_tree.frames), 1)
        np.testing.assert_array_equal(model._live_feature(), saved)

    def test_invalid_configuration(self):
        for opts in (dict(neighbors=0), dict(max_order=-1), dict(capacity=0),
                     dict(share=-.2), dict(strength=1.0)):
            with self.assertRaises(ValueError):
                RecallConfig(**opts)

    def test_invalid_step_does_not_settle_or_overwrite_a_prediction(self):
        mem = TransitionMemory(RecallConfig(), 2)
        pred = mem.advance(1, [1, 2], [.6, .4])
        for args in ((0, [1], [.5, .5]), (-1, [1, 2], [.6, .4]),
                     (0, [1, 2], [1.]), (1, [1, 2], [0., np.nan])):
            with self.assertRaises(ValueError):
                mem.advance(*args)
            self.assertEqual(mem.count, 0)
            np.testing.assert_array_equal(mem.prediction, pred)

    def test_warmup_crossing_chunk_boundary_keeps_the_same_context(self):
        model = build_symbol_world(list("01234"), hidden_dim=16)
        tokens = [1, 4, 0, 3, 1, 2] * 174
        cfg = RecallConfig(capacity=9, neighbors=2)
        ctx = model.context_stream(cfg)
        scores = []
        for i, token in enumerate(tokens[:-1]):
            forecast = ctx.observe(token)
            if i >= 1025 and tokens[i+1]:
                scores.append(-np.log(forecast[tokens[i+1]]))
        result = model.evaluate_stream(tokens, warmup=1025, recall=cfg)
        self.assertEqual(result["tokens"], len(scores))
        self.assertAlmostEqual(result["nll"], np.mean(scores), places=5)
