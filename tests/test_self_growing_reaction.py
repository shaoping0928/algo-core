"""Changed nodes drive the same readers regardless of who wrote them."""
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.reaction import ReactionField
from probes.self_growing.reaction_seed import evaluate


def op(name, *inputs):
    return RuleProgram.compile(ExprNode("call", name, tuple(ExprNode("var", n) for n in inputs)))


class TestReactions(unittest.TestCase):
    def test_one_write_continues_without_new_samples(self):
        field = ReactionField({"b": op("neg", "a"), "c": op("mul", "b", "a")})
        self.assertEqual(field.run({"a": 3}, waves=0), ())
        self.assertTrue(field.pending)
        events = field.run(waves=8)
        self.assertEqual([(e.tick, e.node, e.value) for e in events], [(1, "b", -3), (2, "c", -9)])
        self.assertFalse(field.pending)
        self.assertEqual(field.cost, sum(e.run.cost for e in events))
        self.assertEqual(field.run({"b": -3}, waves=1), ())
        self.assertEqual(field.run({"b": 4}, waves=1)[0].value, 12)

    def test_cycles_use_one_snapshot_and_resume_in_any_registration_order(self):
        rules = {"x": op("neg", "y"), "y": op("neg", "x")}
        whole = ReactionField(rules)
        split = ReactionField(dict(reversed(list(rules.items()))))
        initial = {"x": 2., "y": 5.}
        first = split.run(initial, waves=1)
        self.assertEqual(dict(split.values), {"x": -5., "y": -2.})
        self.assertTrue(split.pending)
        self.assertEqual(first + split.run(waves=4), whole.run(initial, waves=5))
        self.assertEqual(split.cost, whole.cost)
        self.assertEqual(split.values, whole.values)

    def test_no_zero_imputation_or_fabricated_write_after_fault(self):
        field = ReactionField({"a": op("div", "b", "c"), "d": op("neg", "a")})
        self.assertEqual(field.run({"b": 1}, waves=2), ())
        failed, = field.run({"c": 0}, waves=2)
        self.assertEqual(failed.run.status, "fault")
        self.assertNotIn("a", field.values)
        self.assertNotIn("d", field.values)
        with self.assertRaises(ValueError):
            field.run({"c": 2, "b": float("nan")}, waves=1)
        self.assertEqual(field.values["c"], 0.)
        self.assertEqual(field.run({"c": 2}, waves=2)[-1].value, -0.5)

    def test_constant_can_start_activity_without_external_input(self):
        field = ReactionField({"a": RuleProgram.compile(ExprNode("const", 2)), "b": op("neg", "a")})
        self.assertEqual(field.run(waves=2)[-1].value, -2.)
        self.assertEqual(field.run(waves=2), ())
        with self.assertRaises(ValueError):
            ReactionField({"x": op("neg", "feedback.actual")})

    def test_different_experiences_change_the_route_without_teacher_forcing(self):
        left, right = (evaluate(10, rev) for rev in (False, True))
        for run in (left, right):
            self.assertEqual(run["learner_clock"], 128)
            self.assertEqual(run["correct"], run["total"])
        first = [next(e["value"] for e in row["example"] if e["node"] == "x0")
                 for row in (left, right)]
        self.assertAlmostEqual(first[0], 0.5)
        self.assertAlmostEqual(first[1], 2.5)
