"""Only forward cells feeding the chosen result can identify its route."""
import unittest
from unittest.mock import patch

from core.self_growing.operators import ExprNode, LiftedOperator
from core.self_growing.program import RuleProgram
from core.self_growing.tape import Tape, instruction
from core.self_growing.v4.edits import _build_wire_prev_program
from core.self_growing.v4.graph import GraphNode
from core.self_growing.v4.rule_paths import execution_path


def var(name):
    return ExprNode("var", name)


def call(op, *args):
    return ExprNode("call", op, args)


def node(program, expr=None, stateful=False):
    deps = tuple(k for k, _ in program.inputs if k != "feedback.actual")
    return GraphNode("n", "y", program, program.tape, deps, "branch", None,
                     "test", expr_tree=expr, stateful=stateful)


class TestRulePaths(unittest.TestCase):
    def test_nested_switches_include_control_but_skip_inactive_subtrees(self):
        condition = call("select", var("g"), var("u"), var("v"))
        expr = call("select", condition, call("select", var("h"), var("a"), var("b")),
                    call("add", var("c"), var("g")))
        rule = node(RuleProgram.compile(expr, scale=2, bias=3), expr)
        obs = dict(g=0., u=0., v=1., h=.5, a=4., b=7., c=8.)
        self.assertEqual(execution_path(rule, obs), ((0, 1, 1), ("g", "v", "h", "b")))
        obs["g"] = 1.
        self.assertEqual(execution_path(rule, obs), ((1, 0), ("g", "u", "c")))

    def test_existing_forward_image_owns_the_decision(self):
        expr = call("select", call("lt", var("a"), var("b")), var("b"), var("c"))
        rule = node(RuleProgram.compile(expr), expr)
        obs = dict(a=1., b=2., c=3.)
        run = rule.program.run(obs, trace=False)
        obs["a"] = 5.
        with patch.object(RuleProgram, "run", side_effect=AssertionError("replayed the forecast")):
            self.assertEqual(execution_path(rule, obs, run=run), ((0,), ("a", "b")))
        self.assertEqual(execution_path(rule, obs), ((1,), ("a", "b", "c")))

    def test_fault_in_eagerly_evaluated_arm_yields_no_evidence(self):
        expr = call("select", var("g"), var("a"), call("div", var("b"), var("d")))
        rule = node(RuleProgram.compile(expr), expr)
        self.assertEqual(execution_path(rule, dict(g=1., a=2., b=3., d=0.)), (None, ()))
        self.assertEqual(execution_path(rule, dict(g=1., a=2.)), (None, ()))

    def test_compiled_lifted_operator_keeps_only_the_selected_parameters(self):
        body = call("select", *(ExprNode("param", i) for i in range(3)))
        op = LiftedOperator("route", 3, body, None)
        expr = call("route", var("g"), var("x"), var("y"))
        rule = node(RuleProgram.compile(expr, lifted_ops={"route": op}), expr)
        self.assertEqual(execution_path(rule, dict(g=.5, x=3., y=4.)), ((1,), ("g", "y")))

    def test_stateful_drive_is_read_only_and_never_uses_feedback_as_a_dependency(self):
        expr = call("select", var("g"), var("x"), var("y"))
        program, _, _ = _build_wire_prev_program("add_delta", expr, 3.)
        rule = node(program, stateful=True)
        before = rule.image
        obs = {"g": 1., "x": 2., "y": 8., "feedback.actual": 999.}
        self.assertEqual(execution_path(rule, obs), ((0,), ("g", "x")))
        self.assertIs(before, rule.image)
        memory, _, _ = _build_wire_prev_program("add_accum", None, 5.)
        self.assertEqual(execution_path(node(memory, stateful=True), obs), ((), ()))

    def test_ambiguous_tape_control_fails_closed(self):
        for words in ([instruction("copy", 4, 3, when=2)],
                      [instruction("copy", 4, 2), instruction("copy", 4, 3)]):
            program = RuleProgram(Tape.assemble([0., 0., 0.], words),
                                  (("x", 2), ("y", 3)), 4, len(words))
            self.assertEqual(execution_path(node(program), dict(x=1., y=2.)), (None, ()))

    def test_non_branch_input_still_has_a_proven_dependency(self):
        rule = node(RuleProgram.compile(var("x")))
        self.assertEqual(execution_path(rule, dict(x=3., irrelevant=42.)), ((), ("x",)))
