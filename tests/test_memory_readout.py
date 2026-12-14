"""Tests for support-gated memory readout."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.memory_nodes import (
    MemoryContext,
    MemoryGraph,
    MemoryKeys,
    MemoryStats,
)
from core.arch.memory_readout import MemoryReadout


class MemoryReadoutTests(unittest.TestCase):
    def test_single_node_aggregation_and_gate(self) -> None:
        graph = MemoryGraph()
        node = graph.add(
            "frame", [1.0, 0.0],
            {"net": 0.8, "pain": 0.2},
            stats=MemoryStats(count=2, support=2.0),
        )
        readout = MemoryReadout(graph, space="hidden", k=3)
        result = readout.read([1.0, 0.0])
        self.assertAlmostEqual(result.value, 0.8)
        self.assertAlmostEqual(result.pain, 0.2)
        self.assertAlmostEqual(result.support, 2.0)
        self.assertAlmostEqual(result.uncertainty, 0.0)
        self.assertAlmostEqual(result.confidence, 1.0)
        self.assertAlmostEqual(result.gate, 2.0 / 3.0)
        self.assertEqual(result.nodes, [node.id])
        self.assertAlmostEqual(result.scores[0], 1.0)
        self.assertAlmostEqual(result.weights[0], 1.0)

    def test_empty_retrieval_is_zero(self) -> None:
        readout = MemoryReadout(MemoryGraph())
        result = readout.read([1.0, 0.0])
        self.assertEqual(result.nodes, [])
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.consensus, 0.0)
        self.assertEqual(result.gate, 0.0)
        self.assertEqual(result.residual(), (0.0, 0.0))

    def test_before_filter_prevents_future_readout(self) -> None:
        graph = MemoryGraph()
        old = graph.add(
            "frame", [1.0, 0.0], {"net": 1.0},
            context=MemoryContext(episode=0, step=5),
        )
        graph.add(
            "frame", [1.0, 0.0], {"net": 2.0},
            context=MemoryContext(episode=1, step=0),
        )
        readout = MemoryReadout(graph, space="hidden", k=5)
        result = readout.read([1.0, 0.0], before=(0, 6))
        self.assertEqual(result.nodes, [old.id])
        self.assertAlmostEqual(result.value, 1.0)

    def test_uncertainty_lowers_gate(self) -> None:
        graph = MemoryGraph()
        graph.add(
            "frame", [1.0, 0.0], {"net": 1.0},
            stats=MemoryStats(count=1, support=1.0),
        )
        single = MemoryReadout(graph, space="hidden", k=1)
        one = single.read([1.0, 0.0])
        graph.add(
            "frame", [1.0, 0.0], {"net": -1.0},
            stats=MemoryStats(count=1, support=1.0),
        )
        pair = MemoryReadout(graph, space="hidden", k=2, temperature=1.0)
        two = pair.read([1.0, 0.0])
        self.assertGreater(two.uncertainty, 0.0)
        self.assertLess(two.gate, one.gate)
        self.assertAlmostEqual(two.value, 0.0)

    def test_retrieval_confidence_lowers_gate(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [1.0, 0.0], {"net": 1.0})
        graph.add("frame", [0.6, 0.8], {"net": 1.0})
        readout = MemoryReadout(
            graph, space="hidden", k=2, temperature=1.0,
        )
        result = readout.read([1.0, 0.0])
        # top=1.0, second=0.6 -> margin=0.4 -> confidence=0.6.
        self.assertAlmostEqual(result.confidence, 0.6)
        self.assertAlmostEqual(result.gate, 0.3)

    def test_label_disagreement_suppresses_gate(self) -> None:
        graph = MemoryGraph()
        graph.add("preference", [1.0, 0.0], {"net": 1.0, "target": "red"})
        graph.add("preference", [1.0, 0.0], {"net": 1.0, "target": "blue"})
        readout = MemoryReadout(
            graph, space="hidden", k=2, temperature=1.0,
            label_field="target",
        )
        result = readout.read([1.0, 0.0])
        self.assertAlmostEqual(result.consensus, 0.0)
        self.assertAlmostEqual(result.gate, 0.0)

        agreeing = MemoryGraph()
        agreeing.add(
            "preference", [1.0, 0.0], {"net": 1.0, "target": "red"},
        )
        agreeing.add(
            "preference", [1.0, 0.0], {"net": 1.0, "target": "red"},
        )
        readout = MemoryReadout(
            agreeing, space="hidden", k=2, temperature=1.0,
            label_field="target",
        )
        result = readout.read([1.0, 0.0])
        self.assertAlmostEqual(result.consensus, 1.0)
        self.assertGreater(result.gate, 0.0)

    def test_label_only_nodes_are_counted(self) -> None:
        graph = MemoryGraph()
        graph.add("preference", [1.0, 0.0], {"target": "red"})
        readout = MemoryReadout(graph, label_field="target")
        result = readout.read([1.0, 0.0])
        self.assertEqual(result.labels, {"red": 1.0})
        self.assertAlmostEqual(result.value, 0.0)
        self.assertAlmostEqual(result.consensus, 1.0)

    def test_margin_bias_lifts_memory_label(self) -> None:
        graph = MemoryGraph()
        graph.add("preference", [1.0, 0.0], {"target": "blue"})
        readout = MemoryReadout(
            graph, space="hidden", k=1, label_field="target",
        )
        base = np.asarray([2.0, 1.0, 0.0])
        bias = readout.margin_bias(
            base, [1.0, 0.0], label_to_index={"blue": 2}, delta=1.0,
        )
        self.assertGreater(bias[2], 0.0)
        self.assertEqual(int(np.argmax(base + bias)), 2)
        cached = readout.margin_bias(
            base, [1.0, 0.0], label_to_index={"blue": 2}, delta=1.0,
            result=readout.read([1.0, 0.0]),
        )
        np.testing.assert_allclose(cached, bias)

    def test_margin_bias_respects_gate_and_unknown_label(self) -> None:
        graph = MemoryGraph()
        graph.add("preference", [1.0, 0.0], {"target": "blue"})
        readout = MemoryReadout(
            graph, space="hidden", k=1, label_field="target",
        )
        base = np.asarray([2.0, 1.0, 0.0])
        blocked = readout.margin_bias(
            base, [1.0, 0.0], label_to_index={"blue": 2},
            min_gate=0.9,
        )
        np.testing.assert_allclose(blocked, np.zeros(3))
        unknown = readout.margin_bias(
            base, [1.0, 0.0], label_to_index={"red": 0},
        )
        np.testing.assert_allclose(unknown, np.zeros(3))

    def test_min_gate_abstains(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [1.0, 0.0], {"net": 1.0})
        readout = MemoryReadout(graph, min_gate=0.75)
        result = readout.read([1.0, 0.0])
        self.assertTrue(result.abstained)
        self.assertEqual(result.abstain_reason, "gate")
        self.assertEqual(result.gate, 0.0)
        self.assertEqual(result.residual(), (0.0, 0.0))
        self.assertGreater(result.value, 0.0)

    def test_min_consensus_abstains(self) -> None:
        graph = MemoryGraph()
        graph.add("preference", [1.0, 0.0], {"net": 1.0, "target": "red"})
        graph.add("preference", [1.0, 0.0], {"net": 1.0, "target": "blue"})
        readout = MemoryReadout(
            graph, space="hidden", k=2, temperature=1.0,
            label_field="target", min_consensus=0.5,
        )
        result = readout.read([1.0, 0.0])
        self.assertTrue(result.abstained)
        self.assertEqual(result.abstain_reason, "consensus")
        self.assertEqual(result.gate, 0.0)

    def test_thresholds_can_pass(self) -> None:
        graph = MemoryGraph()
        graph.add(
            "frame", [1.0, 0.0], {"net": 1.0, "target": "red"},
        )
        readout = MemoryReadout(
            graph, min_gate=0.5, min_consensus=1.0,
            label_field="target",
        )
        result = readout.read([1.0, 0.0])
        self.assertFalse(result.abstained)
        self.assertAlmostEqual(result.gate, 0.5)

    def test_weights_are_renormalised_after_filtering(self) -> None:
        graph = MemoryGraph()
        graph.add("frame", [1.0, 0.0], {"net": 1.0})
        graph.add("event", [1.0, 0.0], {"label": "x"})
        readout = MemoryReadout(graph, space="hidden", k=2)
        result = readout.read([1.0, 0.0])
        self.assertEqual(result.nodes, [0])
        self.assertAlmostEqual(sum(result.weights), 1.0)
        self.assertAlmostEqual(result.weights[0], 1.0)

    def test_caps_bound_the_residual(self) -> None:
        graph = MemoryGraph()
        graph.add(
            "frame", [1.0, 0.0], {"net": 10.0, "pain": 10.0},
        )
        readout = MemoryReadout(
            graph, space="hidden", max_value=1.0, max_pain=0.5,
        )
        result = readout.read([1.0, 0.0])
        self.assertAlmostEqual(result.value, 1.0)
        self.assertAlmostEqual(result.pain, 0.5)
        self.assertAlmostEqual(result.residual()[0], result.gate)

    def test_extra_space_and_custom_value(self) -> None:
        graph = MemoryGraph()
        node = graph.add(
            "preference",
            keys=MemoryKeys(extra={"focus": [0.0, 1.0, 0.0]}),
            value={"target": "red"},
        )
        readout = MemoryReadout(
            graph, space="focus", k=1,
            value_fn=lambda item: 1.0 if item.value["target"] == "red" else 0.0,
            pain_fn=lambda item: 0.0,
        )
        result = readout.read([0.0, 1.0, 0.0])
        self.assertEqual(result.nodes, [node.id])
        self.assertAlmostEqual(result.value, 1.0)

    def test_missing_numeric_payload_is_skipped(self) -> None:
        graph = MemoryGraph()
        graph.add("event", [1.0, 0.0], {"label": "x"})
        result = MemoryReadout(graph).read([1.0, 0.0])
        self.assertEqual(result.nodes, [])
        self.assertEqual(result.gate, 0.0)


if __name__ == "__main__":
    unittest.main()
