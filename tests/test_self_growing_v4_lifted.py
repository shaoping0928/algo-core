import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import ExprNode
from core.self_growing.v4.lifted import LiftedOperatorBank


def _expr():
    return ExprNode(
        "call", "add",
        (ExprNode("call", "mul", (ExprNode("var", "x0"), ExprNode("var", "x1"))),
         ExprNode("var", "x2")),
    )


class LiftedOperatorTests(unittest.TestCase):
    def test_lift_instantiate_and_compile(self):
        ref = FactRef("test", 0).op("kernel", 0)
        bank = LiftedOperatorBank()
        op = bank.consider(_expr(), ref)
        self.assertIsNotNone(op)
        self.assertEqual(op.arity, 3)
        self.assertIn("$0", op.body.format())
        call = ExprNode(
            "call", op.op_id,
            (ExprNode("var", "a"), ExprNode("var", "b"), ExprNode("var", "c")),
        )
        program = RuleProgram.compile(call, lifted_ops=bank.operations())
        result = program.run({"a": 2.0, "b": 3.0, "c": 4.0})
        self.assertEqual(result.status, "end")
        self.assertEqual(result.image.cells[program.output], 10.0)
        expanded = bank.instantiate(op, (ExprNode("var", "a"), ExprNode("var", "b"), ExprNode("var", "c")))
        self.assertEqual(expanded.format(), "add(mul(a, b), c)")

    def test_bank_survival_and_dedup(self):
        ref = FactRef("test", 0).op("kernel", 0)
        bank = LiftedOperatorBank()
        first = bank.consider(_expr(), ref)
        again = bank.consider(_expr(), ref)
        self.assertEqual(first.op_id, again.op_id)
        self.assertEqual(len(bank.operators), 1)
        bank.record_outcome([first.op_id], True, 0.5)
        bank.record_outcome([first.op_id], True, 0.5)
        self.assertEqual(first.status, "active")
        bank.record_outcome(["nope"], False, 0.0)

    def test_editor_generates_lifted_candidate_and_agent_checkpoint(self):
        ref = FactRef("test", 0).op("kernel", 0)
        agent = UnifiedSelfGrowingAgent(
            ["a", "b", "c"], ("y",),
            kernel_config=UnifiedKernelConfig(enable_lifted_operators=True),
            memory_max_slots=0,
        )
        op = agent.editor.lifted_bank.consider(_expr(), ref)
        rng = np.random.default_rng(0)
        x = rng.uniform(-2, 2, (40, 3))
        y = x[:, 0] * x[:, 1] + x[:, 2]
        mat = {"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}
        spec, mae, trials, ids = agent.editor._try_lifted_operators(
            mat, y, ["a", "b", "c"]
        )
        self.assertIsNotNone(spec)
        self.assertEqual(ids, (op.op_id,))
        self.assertLess(mae, 1e-8)
        node = agent.editor._register_stateless_candidate(
            "y", "compose", spec[0], spec[1], spec[2], mat, y, mat, y,
            trials_used=trials, lifted_ops=ids,
        )
        self.assertIsNotNone(node)
        self.assertEqual(agent.editor.pending_lifted_ops[node.node_id], (op.op_id,))

        path = Path(tempfile.gettempdir()) / "v4_lifted_test.json"
        try:
            agent.save(path)
            restored = UnifiedSelfGrowingAgent.load(path)
            self.assertIn(op.op_id, restored.editor.lifted_bank.operators)
            self.assertEqual(
                restored.editor.pending_lifted_ops[node.node_id],
                (op.op_id,),
            )
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
