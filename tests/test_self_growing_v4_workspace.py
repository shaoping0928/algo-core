import tempfile
import unittest
from pathlib import Path

from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    UnifiedSelfGrowingAgent,
    UnifiedKernelConfig,
    count,
    exists,
    top_k,
    argmax_by,
)
from core.self_growing.v4.edits import ExprNode
from core.self_growing.v4.graph import GraphNode


class WorkspacePrimitiveTests(unittest.TestCase):
    def _agent(self, workspace_updates, *, status="consolidated"):
        ag = UnifiedSelfGrowingAgent(
            ["x"], ("y",), memory_max_slots=0, min_history=1,
            kernel_config=UnifiedKernelConfig(min_shadow_trials=2),
        )
        ag.declare_workspace("w", 0.0)
        expr = ExprNode("var", "w")
        prog = RuleProgram.compile(expr, scale=1.0, bias=0.0)
        origin = ag.kernel.charge_cost(0.0, phase="edit", kind="test_ws", target="n0")
        node = GraphNode(
            "n0", "y", prog, prog.tape, ("w",), "test_ws", origin, "testws",
            expr, stateful=False, status=status,
            workspace_updates=workspace_updates,
        )
        ag.graph.register_node(node)
        return ag

    def test_active_rule_reads_and_updates_workspace_after_settle(self):
        update = ExprNode("call", "add", (ExprNode("var", "w"), ExprNode("const", 1.0)))
        ag = self._agent((("w", update),))
        preds = []
        for t in range(4):
            frame = ag.predict({"x": 0.0})
            preds.append(frame.formal_preds["y"])
            ag.settle(frame, {"y": float(t)}, allow_edits=False)
        self.assertEqual(preds, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(ag.graph.workspace.slots["w"].value, 4.0)
        self.assertTrue(any(
            rec.kind == "workspace_write"
            for rec in ag.kernel.ledger.records.values()
        ))
        self.assertIn("w", ag.preview({"x": 0.0}).node_values)

    def test_shadow_rule_does_not_write_workspace(self):
        update = ExprNode("const", 99.0)
        ag = self._agent((("w", update),), status="shadow")
        for t in range(3):
            frame = ag.predict({"x": 0.0})
            ag.settle(frame, {"y": 0.0}, allow_edits=False)
        self.assertEqual(ag.graph.workspace.slots["w"].value, 0.0)

    def test_workspace_declaration_must_precede_history(self):
        ag = UnifiedSelfGrowingAgent(["x"], ("y",), memory_max_slots=0)
        ag.settle(ag.predict({"x": 0.0}), {"y": 0.0}, allow_edits=False)
        with self.assertRaises(RuntimeError):
            ag.declare_workspace("late", 0.0)

    def test_workspace_and_updates_checkpoint_roundtrip(self):
        update = ExprNode("call", "add", (ExprNode("var", "w"), ExprNode("const", 2.0)))
        ag = self._agent((("w", update),))
        for _ in range(2):
            frame = ag.predict({"x": 0.0})
            ag.settle(frame, {"y": 0.0}, allow_edits=False)
        path = Path(tempfile.gettempdir()) / "v4_workspace_test.json"
        try:
            ag.save(path)
            restored = UnifiedSelfGrowingAgent.load(path)
            self.assertEqual(restored.graph.workspace.slots["w"].value, 4.0)
            self.assertEqual(
                len(restored.graph.nodes["n0"].workspace_updates), 1
            )
            self.assertEqual(
                restored.preview({"x": 0.0}).formal_preds["y"], 4.0
            )
        finally:
            path.unlink(missing_ok=True)

    def test_workspace_slot_is_available_as_editor_source(self):
        ag = UnifiedSelfGrowingAgent(
            ["x"], ("y",), max_history=32, memory_max_slots=0, min_history=1,
        )
        ag.declare_workspace("w", 0.0)
        for i in range(10):
            frame = ag.predict({"x": float(i)})
            ag.settle(frame, {"y": float(i)}, allow_edits=False)
        self.assertIn("w", ag.editor._allowed_sources("y"))

    def test_aggregate_primitives(self):
        rows = [("a", 2), ("b", 2), ("c", 1)]
        self.assertEqual(count(rows), 3)
        self.assertEqual(count(rows, lambda r: r[1] == 2), 2)
        self.assertTrue(exists(rows, lambda r: r[1] == 1))
        self.assertFalse(exists(rows, lambda r: r[1] > 5))
        self.assertEqual(top_k(rows, 2, score=lambda r: r[1]), [("a", 2), ("b", 2)])
        self.assertEqual(argmax_by(rows, lambda r: r[1]), ("a", 2))
        self.assertIsNone(argmax_by([], lambda r: r))


if __name__ == "__main__":
    unittest.main()
