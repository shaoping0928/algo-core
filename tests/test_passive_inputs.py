"""First-choice cues use committed summaries and one bounded association hop."""
from math import tanh
import unittest
from unittest.mock import patch

from core.arch import ExperienceTree, Node, NodeBank, NodeReasoningConfig
from core.arch.edges import EdgeBank
from core.arch.node_recall import Operand, Prefix
from core.arch.passive_inputs import PassiveFrame, PassiveLayout, select_entry_cue
from core.arch.types import Signal, Transition


def spread(layout, current, targets, limit=32):
    prefix = Prefix(ExperienceTree(), 0, 0, current, 0, 64)
    cfg = NodeReasoningConfig(association_spread=True, spread_limit=limit)
    return PassiveFrame(prefix, layout, None, targets, cfg)


class PassiveInputTests(unittest.TestCase):
    def test_circuit_offsets_follow_feature_order_and_vector_node_owners(self):
        bank = NodeBank([Node(79, "pair", "observed", 0, 2, True),
                         Node(7, "hidden", "latent", 2, 3, False),
                         Node(31, "last", "observed", 3, 4, True)])
        edges = EdgeBank()
        edges.observe_association(79, 31)
        edges.observe_association(7, 31)
        edges.observe_association(-1, 31)
        edges.observe_transition(79, 31, action=0, outcome={"pain": 1.})
        edges.observe_derivation(79, 31, sign=-1)
        layout = PassiveLayout((79, 79, 31), bank, edges)
        prefix = Prefix(ExperienceTree(), 0, 0, (0., -1., 0.), 0, 64)
        cfg = NodeReasoningConfig(passive_inputs=True, association_spread=True)
        frame = PassiveFrame(prefix, layout, range(12), (0, 1, 2), cfg)
        values = frame.inputs(2, (Operand("change", 0), Operand("change", 1)))
        self.assertEqual(frame.links, 2)  # One symmetric link, not two votes from the pair.
        self.assertEqual(values["entry.0.excite"], .5*tanh(1.))
        self.assertEqual(values["entry.0.cap"], tanh(8))
        self.assertEqual(values["entry.1.fast"], values["entry.2.fast"])
        self.assertNotEqual(values["entry.1.activity"], values["entry.2.activity"])
        self.assertLessEqual(values.keys(), set(frame.names(2)))

    def test_only_live_episode_and_passage_aggregates_without_frame_reads(self):
        tree = ExperienceTree()
        tree.append(Transition((0.,), 0, (1.,), Signal(), 0, 0), cut="boundary")
        tree.append(Transition((1.,), 0, (4.,), Signal(), 0, 1))
        layout = PassiveLayout((17,))
        cfg = NodeReasoningConfig(passive_inputs=True)
        with patch.object(tree, "frames", None), patch.object(Prefix, "read", side_effect=AssertionError):
            def inputs(ep):
                prefix = Prefix(tree, 2, ep, (4.,), 0, 64)
                return PassiveFrame(prefix, layout, None, (0,), cfg).inputs(0, ())
            self.assertEqual(inputs(0)["entry.0.passage"], tanh(3.))
            self.assertEqual(inputs(0)["entry.0.episode"], tanh(2.))
            self.assertEqual(inputs(1), {"entry.history": 0., "entry.0.activity": tanh(4.)})
            earlier = Prefix(tree, 1, 0, (1.,), 0, 64)
            frame = PassiveFrame(earlier, layout, None, (0,), cfg)
            self.assertNotIn("entry.0.passage", frame.inputs(0, ()))

    def test_competition_inhibition_and_synchronous_propagation(self):
        edges = EdgeBank()
        edges.observe_association(0, 1)
        edges.observe_association(1, 2)
        layout = PassiveLayout(range(3), edges=edges)
        one = spread(layout, (1., 0., 0.), (1, 2))
        self.assertGreater(one.spread[1][-1], 0.)
        self.assertEqual(one.spread[2][-1], 0.)  # No second hop via node 1.
        both = spread(layout, (1., 0., -1.), (1,))
        excite, inhibit, competition, net = both.spread[1]
        self.assertEqual((both.excitations, both.inhibitions), (1, 1))
        self.assertEqual(inhibit, 0.)
        self.assertGreater(competition, 0.)
        self.assertTrue(0. < net < excite <= 1.)
        edges.observe(1, 2, "association", sign=-1)
        negative = spread(PassiveLayout(range(3), edges=edges), (0., 0., 1.), (1,))
        self.assertLess(negative.inputs(1, ())["entry.0.net"], 0.)
        self.assertGreater(spread(layout, (0., 0., 1.), (1,)).spread[1][-1], 0.)

    def test_dense_graph_respects_local_and_global_budgets(self):
        edges = EdgeBank()
        for i in range(8):
            for j in range(i):
                edges.observe_association(i, j, amount=i+j)
        layout = PassiveLayout(range(8), edges=edges)
        self.assertEqual(len(layout.incoming[0]), 4)
        frame = spread(layout, (1e6,)*8, range(8), limit=3)
        self.assertEqual(frame.links, 3)
        self.assertEqual(len(frame.spread), 3)
        self.assertTrue(all(0. < row[-1] <= 1. for row in frame.spread.values()))
        smaller = PassiveLayout(range(8), edges=edges, limit=2)
        self.assertEqual(spread(smaller, (1.,)*8, range(8)).links, 2)
        for cfg in (dict(spread_limit=0), dict(passive_inputs=1), dict(association_spread=1)):
            with self.assertRaises(ValueError):
                NodeReasoningConfig(**cfg)

    def test_first_window_partition_is_frozen_and_requires_replicated_contrast(self):
        low, high = [({"x": 0.}, False)]*4, [({"x": 1.}, True)]*4
        reset = [({"entry.history": 0.}, True)]*4
        first = low + high + reset
        cue = select_entry_cue(first + first, len(first))
        self.assertEqual(cue.threshold, .5)
        self.assertEqual((cue.bit({}), cue.bit({"x": .5}), cue.bit({"x": 1})), (-1., 0., 1.))
        reversed_labels = [(v, not y) for v, y in low + high]
        shifted = [({"x": v["x"] + 2}, y) for v, y in low + high]
        for other in (reversed_labels, shifted, low + high[:1], low + [({}, True)]*4):
            self.assertIsNone(select_entry_cue(first + other, len(first)))
