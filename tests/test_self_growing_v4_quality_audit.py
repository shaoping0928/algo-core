"""Regression tests for V4 quality-audit fixes."""
from __future__ import annotations

import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    GraphNode,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.metacontrol import MetaControlAgent


def _node(agent, nid: str, expr: ExprNode, *, status: str = "provisional") -> GraphNode:
    program = RuleProgram.compile(expr, limit=64)
    origin = agent.kernel.charge_cost(0.0, phase="edit", kind="test", target=nid)
    node = GraphNode(
        node_id=nid,
        target_port="y",
        program=program,
        image=program.tape,
        deps=tuple(sorted(expr.referenced_vars())),
        edit_kind="compose",
        origin_ref=origin,
        canonical_key=nid,
        expr_tree=expr,
        status=status,
        created_step=0,
    )
    assert agent.graph.register_node(node)
    return node


class TestQualityAuditFixes(unittest.TestCase):
    def test_missing_or_nonfinite_inputs_are_rejected(self):
        ag = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",))
        for bad in ([1.0], {"x0": 1.0}, [1.0, float("nan")], {"x0": 1.0, "x1": float("inf")}):
            with self.assertRaises(ValueError):
                ag.predict(bad)
        self.assertIsNone(ag.kernel._pending)
        with self.assertRaises(ValueError):
            ag.kernel.freeze({"x0": 1.0})
        self.assertIsNone(ag.kernel._pending)

        # Internal sparse feature vectors remain explicit opt-in.
        internal = UnifiedSelfGrowingAgent(["f0", "f1"], ("y",), sparse_inputs=True)
        frame = internal.preview({"f0": 2.0})
        self.assertEqual(frame.node_values["f1"], 0.0)
        meta = MetaControlAgent().meta_agent
        self.assertTrue(meta.sparse_inputs)
        self.assertIn("meta_voc", meta.preview({"int_res_struct": 1.0}).formal_preds)

    def test_baseline_competes_with_active_rules(self):
        ag = UnifiedSelfGrowingAgent(["x"], ("y",))
        node = _node(ag, "n0", ExprNode("const", 100.0))
        node.live_uses = 20
        node.selection_losses = [(10.0, 0.1)] * 20
        ag.graph.port_mean["y"] = 0.5
        ag.graph.port_base_losses["y"] = [0.1] * 20
        frame = ag.preview([0.0])
        self.assertIsNone(frame.chosen_nodes["y"])
        self.assertEqual(frame.formal_preds["y"], 0.5)

        node.selection_losses = [(0.1, 10.0)] * 20
        ag.graph.port_base_losses["y"] = [10.0] * 20
        frame = ag.preview([0.0])
        self.assertEqual(frame.chosen_nodes["y"], "n0")

    def test_selection_risk_includes_large_losses(self):
        ag = UnifiedSelfGrowingAgent(["x"], ("y",))
        node = _node(ag, "n0", ExprNode("const", 0.0))
        node.selection_losses = [(0.1, 0.1)] * 19 + [(100.0, 0.1)]
        risk = ag.kernel.selection_risk(node)
        self.assertGreater(risk, 4.0)

    def test_deep_dormant_dependency_chain_wakes_transitively(self):
        ag = UnifiedSelfGrowingAgent(["x"], ("y",))
        n0 = _node(ag, "n0", ExprNode("call", "mul", (
            ExprNode("var", "x"), ExprNode("const", 2.0))), status="dormant")
        n1 = _node(ag, "n1", ExprNode("call", "add", (
            ExprNode("var", "n0"), ExprNode("const", 1.0))), status="dormant")
        n2 = _node(ag, "n2", ExprNode("call", "mul", (
            ExprNode("var", "n1"), ExprNode("const", 3.0))), status="dormant")
        ag.graph.invalidate_topo()
        for step, x in enumerate((-0.8, -0.4, 0.0, 0.4, 0.8)):
            y = 6.0 * x + 3.0
            ag.graph.record_history(
                step, {"x": x}, {"y": y}, {"y": y},
            )
        woken = ag.kernel.try_wake_dormant("y")
        self.assertEqual(set(woken), {n0.node_id, n1.node_id, n2.node_id})
        self.assertTrue(all(n.status == "consolidated" for n in (n0, n1, n2)))


if __name__ == "__main__":
    unittest.main()
