"""Expression parity, bounded execution and isolation of feedback on rule tapes."""
from collections import defaultdict
from dataclasses import replace
import unittest

from core.arch.provenance import FactRef
from core.self_growing.operators import ExprNode, LiftedOperator, default_atomic_seed
from core.self_growing.program import RuleProgram
from core.self_growing.tape import OPCODES, PC, Tape, instruction


X, Y, Z = (ExprNode("var", name) for name in "xyz")
P, Q = (ExprNode("param", i) for i in range(2))
ORIGIN = FactRef("program", 0).op("lift", 0)


def call(name, *args):
    return ExprNode("call", name, args)


class RuleProgramTests(unittest.TestCase):
    def test_seed_atoms_leaves_and_affine_calibration(self):
        nodes = dict(x=-2.5, y=3., z=7.)
        expressions = [X, ExprNode("const", 4.)]
        for name, atom in default_atomic_seed().items():
            expressions.append(call(name, *(X, Y, Z)[:atom.arity]))
        for expr in expressions:
            with self.subTest(expr=expr.format()):
                program = RuleProgram.compile(expr, scale=-.5, bias=2.)
                run = program.run(nodes)
                self.assertEqual(run.status, "end")
                self.assertEqual(run.image.cells[program.output], -.5 * expr.eval_dict(nodes) + 2.)
                self.assertEqual([OPCODES[s.word[0]] for s in run.steps[-2:]], ["mul", "add"])
                self.assertEqual(program.split, program.tape.size)
                self.assertEqual(run.cost, 2 * program.split)

    def test_nested_lifts_bind_computed_arguments_once_and_freeze_the_body(self):
        ops = {
            "twice": LiftedOperator("twice", 1, call("add", P, P), ORIGIN),
            "diff": LiftedOperator("diff", 2, call("sub", call("twice", Q), P), ORIGIN),
        }
        expr = call("diff", X, call("twice", call("mul", X, Y)))
        program = RuleProgram.compile(expr, lifted_ops=ops)
        nodes = dict(x=2., y=-3.)
        expected = expr.eval_dict(nodes, lifted_ops=ops)
        ops["twice"].body = ExprNode("const", 42.)
        run = program.run(nodes)
        self.assertEqual(run.image.cells[program.output], expected)
        self.assertEqual([OPCODES[s.word[0]] for s in run.steps], ["mul", "add", "add", "sub"])
        self.assertEqual(tuple(name for name, _ in program.inputs), ("x", "y"))

    def test_eager_failure_and_budget_exhaustion_keep_the_original_image(self):
        expr = call("select", X, Y, call("div", X, Z))
        nodes = dict(x=1., y=2., z=1e-10)
        self.assertIsNone(expr.eval_dict(nodes))
        program = RuleProgram.compile(expr, limit=1)
        run = program.run(nodes)
        self.assertEqual((run.image, run.status, run.cost), (program.tape, "fault", 2))
        short = program.run(dict(nodes, z=1.), trace=False)
        self.assertEqual((short.image, short.status, short.cost, short.steps),
                         (program.tape, "limit", 2, ()))

    def test_unsupported_bindings_recursion_and_exponential_expansion_are_rejected(self):
        ops = {
            "a": LiftedOperator("a", 1, call("b", P), ORIGIN),
            "b": LiftedOperator("b", 1, call("a", P), ORIGIN),
            "free": LiftedOperator("free", 1, Y, ORIGIN),
            "host": lambda x: x,
        }
        for expr in (P, call("a", X), call("free", X), call("host", X), call("add", X),
                     call("unknown", X), ExprNode("const", float("inf"))):
            with self.subTest(expr=expr.format()), self.assertRaises(ValueError):
                RuleProgram.compile(expr, lifted_ops=ops)
        # A compact DAG with no recursion and almost no work per leaf.
        expr = X
        for _ in range(30):
            expr = call("add", expr, expr)
        with self.assertRaisesRegex(ValueError, "expansion"):
            RuleProgram.compile(expr)

    def test_invalid_and_absent_nodes_fault_before_any_fetch(self):
        program = RuleProgram.compile(X)
        empty = defaultdict(float)
        for nodes in (empty, {"x": 1e13}, {"x": float("nan")}, {"x": None}, {"x": "2"}):
            run = program.run(nodes)
            self.assertEqual((run.status, run.image, run.cost, run.steps),
                             ("fault", program.tape, 0, ()))
        self.assertEqual(empty, {})

    def test_prediction_uses_last_outcome_and_feedback_can_rewrite_future_code(self):
        class GuardedNodes(dict):
            def get(self, name):
                if name == "feedback.actual":
                    raise AssertionError("prediction looked up the new label")
                return super().get(name)

        tape = Tape.assemble([0, 1, 0, OPCODES.index("sub")], [
            instruction("add", 4, 2, 3),
            instruction("copy", 6, 5),
        ])
        program = RuleProgram(tape, (("x", 2), ("feedback.actual", 3)), 4, split=1, limit=1)
        first = program.run(GuardedNodes({"x": 5, "feedback.actual": 99}))
        self.assertEqual((first.status, first.image.cells[4]), ("end", 6))
        for missing in ({"x": 9}, {"feedback.actual": 2}):
            failed = program.run(missing, image=first.image, feedback=True)
            self.assertEqual((failed.status, failed.image), ("fault", first.image))
        settled = program.run({"x": 9, "feedback.actual": 2}, image=first.image, feedback=True)
        self.assertEqual((settled.status, settled.image.cells[2:5]), ("end", (9, 2, 6)))
        self.assertEqual([step.pc for step in settled.steps], [1])
        next_run = program.run(GuardedNodes(x=5), image=settled.image)
        self.assertEqual(next_run.image.cells[4], 3)
        self.assertEqual(program.run({"x": 5}).image.cells[4], 6)

    def test_ports_are_always_read_only_and_jumps_cannot_cross_phases(self):
        for word in (instruction("copy", 2, 3), instruction("copy", 3, 2),
                     instruction("copy", PC, 2)):
            tape = Tape.assemble([0, 0, 0], [word, word])
            program = RuleProgram(tape, (("x", 2), ("feedback.actual", 3)), 4, split=1)
            for feedback in (False, True):
                nodes = {"x": 0 if feedback else 2, "feedback.actual": 1}
                run = program.run(nodes, feedback=feedback)
                self.assertEqual((run.status, run.image), ("fault", tape))

    def test_identity_includes_bindings_code_and_limits(self):
        program = RuleProgram.compile(call("add", X, Y))
        other = replace(program, inputs=program.inputs[::-1])
        self.assertIn(other.key(), {program.key()})
        for variant in (RuleProgram.compile(call("sub", X, Y)), RuleProgram.compile(call("add", X, Z)),
                        replace(program, limit=7), replace(program, split=0)):
            self.assertNotEqual(program.key(), variant.key())
        for kwargs in (dict(limit=0), dict(split=2), dict(output=PC), dict(output=program.tape.base),
                       dict(inputs=(("x", 2), ("x", 3))), dict(inputs=(("x", 2), ("y", 2))),
                       dict(inputs=(("x", PC),))):
            with self.assertRaises(ValueError):
                replace(program, **kwargs)
        with self.assertRaises(ValueError):
            program.run({}, image=Tape.assemble([], []))
