from copy import deepcopy
from dataclasses import replace
import pickle
import unittest

import numpy as np

from core.arch import RegisterConfig, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.decision_registers import DecisionRegisters
from core.arch.register_feedback import prediction_support
from core.arch.reference import WindowMemory
from core.arch.value_concepts import _examples
from probes.register_transfer import CueControl


def make(capacity=2):
    return build_reference_q_system(
        lambda i: CueControl(i, "serial", "last"),
        SystemConfig(seed=4300001, epsilon=1., max_episode_steps=6),
        registers=RegisterConfig(scope="adaptive", second="adaptive", reinterpret=True,
                                 feedback="observe", concept_lag=5, value_concepts=capacity))


class SharedPoolTests(unittest.TestCase):
    def test_scope_prefers_supported_record_then_pair_then_atom(self):
        reg = DecisionRegisters(RegisterConfig(scope="adaptive"), [(0, 0), (1, 0), (2, 0)])
        a, b, c = binding = ((0, 0, 1.), (1, 0, 2.), (2, 0, 3.))
        record, pair = ("record", binding), ("pair", a, b)
        reg.retention.update({record: .1, pair: .2, a: .8})
        reg.support.update({record: 2, pair: 3})
        self.assertEqual(reg.effect(binding), .1)
        reg.support[record] = 1
        self.assertEqual(reg.effect(binding), .2)
        reg.support[pair] = 1
        self.assertEqual(reg.effect(binding), .8)
        self.assertEqual(reg.effect((c,)), 0.)

    def test_irreproducible_axis_only_removed_from_contrast(self):
        from probes.register_shared import NoisyCue
        m = build_reference_q_system(
            lambda i: NoisyCue(i, "serial", "last"),
            SystemConfig(seed=97, epsilon=1., max_episode_steps=6),
            registers=RegisterConfig(scope="adaptive", feedback="observe"))
        train = m.fit(m.collect_round(6*64))
        reg = m.value.state_map
        self.assertNotIn((1, 0), reg.query_axes)
        self.assertIn((0, 0), reg.query_axes)
        self.assertTrue(reg.fitted)
        row = train[2]
        event = row.state.info["register_step"]
        self.assertEqual(len(event.query), 7)
        other = deepcopy(row.state)
        other.vector[1] += .25
        self.assertFalse(any(prediction_support(reg.feedback_support, other, event, row.action)))
        self.assertFalse(np.array_equal(reg.transform(row.state), reg.transform(other)))

    def test_basis_is_separate_from_world_and_factual_reads(self):
        m = make()
        rows = m.collect_round(6*160)
        reference = deepcopy(m)
        original = reference.value.state_map
        original.config = replace(original.config, value_concepts=0)
        reference.fit(rows)
        train = m.fit(rows)
        reg = m.value.state_map
        self.assertEqual(reference.experience_tree.concept_rounds, m.experience_tree.concept_rounds)
        np.testing.assert_array_equal(reference.world.weights, m.world.weights)
        np.testing.assert_array_equal(m._register_evidence.weights, reference._register_evidence.weights)
        self.assertEqual(reg.retention, original.retention)
        self.assertTrue(reg.value_report["accepted"])
        self.assertIsNone(m._register_evidence.state_map.value_graph)
        self.assertFalse(any(n["op"] == "action" for n in reg.value_graph.nodes.values()))
        self.assertLessEqual(len(reg.value_graph.roots), 2)
        self.assertEqual(reg.value_report["train"], 120*6)
        self.assertEqual(reg.value_report["held"], 40*6)
        for r in train[-6:]:
            state = r.state
            inputs = m.world.concept_inputs(state.vector[None])
            base = original.transform(state)
            active = reg.transform(state)
            np.testing.assert_array_equal(active[:len(base)-1], base[:-1])
            np.testing.assert_allclose(active[len(base)-1:-1], reg.value_graph.columns(inputs)[0])
            noisy = deepcopy(state)
            noisy.vector[7:] += 4.
            np.testing.assert_array_equal(base, original.transform(noisy))
        replay = m.encode_transitions(rows[-3:], observe_regions=False, observe_edges=False)
        for a, b in zip(replay, train[-3:]):
            np.testing.assert_array_equal(a.state.vector, b.state.vector)
        self.assertEqual(len(m.experience_tree.frames), 160*6)
        snapshot = pickle.dumps(reg)
        m.evaluate(8)
        self.assertEqual(snapshot, pickle.dumps(reg))
        # Reapplying a replay cannot generate a new candidate round.
        active_graph = reg.value_graph
        m.fit(rows)
        self.assertEqual(len(m.experience_tree.concept_rounds), 1)
        self.assertIs(active_graph, reg.value_graph)
        extra = m.collect_round(6*16)
        for raw, encoded in zip(extra, m.encode_transitions(extra)):
            np.testing.assert_allclose(raw.info["register_q"], m.value.q_values(encoded.state))
        m.fit(rows+extra)
        self.assertEqual(len(m.experience_tree.concept_rounds), 2)
        self.assertEqual(reg.feedback.settled, len(extra))

    def test_no_incomplete_or_reconstructed_examples(self):
        m = make()
        rows = m.fit(m.collect_round(6*32))
        data = _examples(m.experience_tree, rows[1:-1], m.value, m.world)
        self.assertEqual(len(data[0]), 30*6)
        self.assertEqual(int(data[0].sum()), 7*6)
        with self.assertRaises(ValueError):
            _examples(m.experience_tree, rows + rows[-1:], m.value, m.world)
        with self.assertRaises(ValueError):
            _examples(m.experience_tree, m.value.state_map.reinterpret(rows), m.value, m.world)

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            RegisterConfig(value_concepts=1)
        with self.assertRaises(ValueError):
            RegisterConfig(concept_lag=-1)
        with self.assertRaises(ValueError):
            build_reference_q_system(lambda i: CueControl(i, "serial", "last"),
                                     registers=RegisterConfig(concept_lag=3),
                                     memory=WindowMemory(7, history=2))
