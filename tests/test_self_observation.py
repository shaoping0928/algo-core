import pickle
import unittest

import numpy as np

from core.arch import (
    MemoryContext, MemoryNode, MemoryRegisterBank, Node, NodeBank, RecallConfig,
    RegisterObservation, State, SystemConfig, build_symbol_world,
)
from core.arch.factory import build_reference_system
from core.arch.self_observation import observed_components
from core.arch.toy import CueDelayWalk


def node(uid, parts, *, step=0, schema="v1", hidden=(1, 0)):
    return MemoryNode.from_key(
        uid, "record", hidden, {"net": 12345, "next": 98765},
        context=MemoryContext(episode=0, step=step, schema=schema,
                              nodes={"observed": parts}),
    )


def capture(bank):
    return RegisterObservation.capture(
        bank, [(0, 0, 1.)], before=(0, 2), schema="v1", hidden=[1, 0],
    )


class RegisterViewTests(unittest.TestCase):
    def test_no_mutation_no_future_no_hindsight_or_invalidated_nodes(self):
        bank = MemoryRegisterBank(6)
        nodes = [node(0, [(1, 0, 0.)]), node(1, [], step=2),
                 node(2, [], schema="v2"), node(3, []), node(4, [], step=None)]
        bank.sync(nodes)
        nodes[3].active = False
        bank.tick()
        stale = bank.write(node(5, []))
        stale.node.active = False
        saved = pickle.dumps(bank)
        view = capture(bank)
        self.assertEqual(pickle.dumps(bank), saved)
        self.assertEqual([b.record for b in view.bindings], [0])
        self.assertNotIn("12345", repr(view))
        self.assertNotIn("98765", repr(view))
        nodes[0].context.nodes.observed = ()
        self.assertEqual(view.bindings[0].content, ((1, 0, 0.),))
        self.assertEqual(view.project([(1, 0)])[-6:-4].tolist(), [0., 1.])
        self.assertEqual(view.project([(2, 0)])[-6:-4].tolist(), [0., 0.])

    def test_generation_and_permutation(self):
        a = node(10, [(0, 0, 1), (2, 0, 1)])
        b = node(30, [(0, 0, -1), (2, 0, -1)], hidden=(0, 1))
        bank = MemoryRegisterBank(2)
        bank.sync([a, b])
        view = capture(bank)
        bank.clear()
        bank.sync([b, a])
        swapped = capture(bank)
        self.assertEqual(swapped.bindings[0].generation, view.bindings[0].generation + 1)
        axes = [(2, 0)]
        np.testing.assert_array_equal(view.project(axes), swapped.project(axes))
        a.context.nodes.observed = ((0, 0, 1), (2, 0, -1))
        b.context.nodes.observed = ((0, 0, -1), (2, 0, 1))
        changed = capture(bank)
        self.assertEqual(view.features(), changed.features())
        self.assertEqual(view.project(axes)[-6], changed.project(axes)[-6])
        self.assertEqual(view.project(axes)[-4], -changed.project(axes)[-4])
        self.assertEqual(view.project(axes)[-2], -changed.project(axes)[-2])
        self.assertEqual(view.project(axes)[-4], 1.)

    def test_layout_and_batch_preserve_input_namespace(self):
        bank = NodeBank([Node(0, "pair", "observed", 0, 2, True),
                         Node(1, "latent", "latent", 2, 3, False)])
        state = bank.annotate(State([1., 0., 23.], node_values={-1: 99.}))
        self.assertEqual(observed_components(state), ((0, 0, 1.), (0, 1, 0.)))
        view = capture(MemoryRegisterBank(2))
        axes = [(0, 0), (0, 1)]
        layout = bank.internal_input_layout(view.feature_names(axes))
        shadow = view.annotate(state, layout, axes)
        self.assertEqual(len(bank.input_nodes), 3)
        self.assertEqual(state.node_values, {-1: 99.})
        self.assertEqual(shadow.node_values[-1], 99.)
        np.testing.assert_array_equal(state.vector, shadow.vector)
        actual = layout.input_values(shadow)
        np.testing.assert_array_equal([actual[k] for k in view.feature_names(axes)],
                                      view.project(axes))
        np.testing.assert_array_equal(view.batch([view], axes)[0], view.project(axes))
        self.assertEqual(view.batch([], axes).shape, (0, len(view.feature_names(axes))))
        other = RegisterObservation.capture(MemoryRegisterBank(1), (), before=(0, 1), schema="v2")
        with self.assertRaises(ValueError):
            view.batch([view, other])

    def test_real_stream_and_batch_agree_and_do_not_look_ahead(self):
        model = build_symbol_world(list("0abcd"), hidden_dim=16)
        cfg = RecallConfig(register_control=True, capacity=8, neighbors=3)
        tokens = [1, 2, 1, 3, 0, 4, 1, 3] * 130
        direct, batch, suffix = [], [], []
        session = model.context_stream(cfg, register_observer=direct.append)
        reference = model.context_stream(cfg)
        for token in tokens[:-1]:
            np.testing.assert_array_equal(session.observe(token), reference.observe(token))
        session.observe(2, observed=False)
        self.assertEqual(len(direct), len(tokens)-1)
        actual = model.evaluate_stream(tokens, recall=cfg, register_observer=batch.append)
        self.assertEqual(actual, model.evaluate_stream(tokens, recall=cfg))
        self.assertEqual(len(batch), len(direct))
        axes = [(n, 0) for n in range(1, 5)]
        np.testing.assert_allclose(RegisterObservation.batch(batch, axes),
                                   RegisterObservation.batch(direct, axes), atol=1e-5)
        changed = model.context_stream(cfg, register_observer=suffix.append)
        for token in tokens[:32] + [2, 2]:
            changed.observe(token)
        self.assertEqual(direct[:32], suffix[:32])
        self.assertTrue(any(v.bindings for v in direct))
        for i, view in enumerate(direct):
            for b in view.bindings:
                self.assertLess(b.source[1], i)
                self.assertEqual(b.content, ((tokens[b.source[1]+1], 0, 1.),))

    def test_invalid_ids_never_alias_the_last_node(self):
        a, b = [build_symbol_world(list("0abc"), hidden_dim=16) for _ in range(2)]
        tokens = [1, 4, 2, -1, 3, 2**32+2, 1] * 5
        normalized = [a.encoder.symbol_id(t) for t in tokens]
        np.testing.assert_array_equal(a.encoder.normalize_ids(tokens), normalized)
        a.fit_stream(tokens, epochs=1)
        b.fit_stream(normalized, epochs=1)
        self.assertEqual(a.evaluate_stream(tokens), b.evaluate_stream(normalized))

    def test_control_collection_and_evaluation_are_isolated(self):
        def create():
            return build_reference_system(
                CueDelayWalk, SystemConfig(max_episode_steps=5, experience_tree=True),
                node_bank=NodeBank([Node(0, "vector", "observed", 0, 4, True)]))
        a, b = create(), create()
        train, evaluation = [], []
        rows = a.collect_round(48, register_observer=train.append, register_slots=2)
        baseline = b.collect_round(48)
        self.assertEqual(len(train), len(rows))
        self.assertEqual(len(rows), len(a.experience_tree.frames))
        self.assertEqual([r.action for r in rows], [r.action for r in baseline])
        for row, view in zip(rows, train):
            self.assertEqual((row.episode, row.step), view.before)
            self.assertEqual(len(view.bindings), min(row.step, 2))
            self.assertTrue(all(n.source[0] == row.episode for n in view.bindings))
        a.fit(rows)
        b.fit(baseline)
        self.assertEqual(a.evaluate(6, register_observer=evaluation.append), b.evaluate(6))
        self.assertEqual(len(rows), len(a.experience_tree.frames))
        self.assertTrue(all(not v.bindings for v in evaluation if v.before[1] == 0))
