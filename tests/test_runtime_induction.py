"""The same expression search scores task outputs and settled operation values."""
from itertools import product
from random import Random
import unittest

from core.arch.runtime_induction import evaluate, induce


class RuntimeInductionTests(unittest.TestCase):
    def test_tagged_leaves_and_unavailable_inputs(self):
        term = ("add", ("node", "cost.1"), ("const", 1))
        self.assertEqual(evaluate(term, {"cost.1": 4, "1": 70}), 5)
        self.assertIsNone(evaluate(term, {}))
        self.assertIsNone(evaluate(term, {"cost.1": True}))
        self.assertIsNone(evaluate(term, {"cost.1": float("nan")}))
        self.assertIsNone(evaluate(("div", ("node", "v"), ("const", 0)), {"v": 1}))
        self.assertIsNone(evaluate(("unknown", ("node", "v")), {"v": 1}))
        self.assertIsNone(evaluate(None, {}))

    def test_copy_is_an_immutable_reference_not_a_remembered_answer(self):
        rows = tuple(({"const": i, "node": 75}, i) for i in range(12))
        term = induce(rows)
        self.assertEqual(term, ("node", "const"))
        self.assertEqual(evaluate(term, {"const": -97}), -97)

    def test_reordered_operand_strength_keeps_a_single_commutative_binding(self):
        for first, second in ((20, 1), (1, 20)):
            rows = tuple(({"a": first * a, "b": second * b}, first * a + second * b)
                         for a, b in product((-1, 1), repeat=2)) * 4
            self.assertEqual(induce(rows), ("add", ("node", "a"), ("node", "b")))

    def test_arithmetic_and_two_layers_transfer_to_unseen_operands(self):
        rng = Random(812)
        data = [dict(a=rng.randrange(-8, 8), b=rng.randrange(1, 12), c=rng.randrange(-8, 8))
                for _ in range(36)]
        other = dict(a=23, b=7, c=-13)
        for compute in (lambda a, b, c: a + b, lambda a, b, c: a - b,
                        lambda a, b, c: a / b, lambda a, b, c: a * a,
                        lambda a, b, c: (a + b) * c, lambda a, b, c: a * b + c):
            term = induce(tuple((x, compute(**x)) for x in data))
            with self.subTest(term=term):
                self.assertEqual(evaluate(term, other), compute(**other))

    def test_boolean_composition_preserves_type(self):
        data = tuple(dict(zip("abc", bits)) for bits in product((False, True), repeat=3))
        for truth in (lambda a, b, c: not c, lambda a, b, c: a ^ b,
                      lambda a, b, c: (a or b) and c):
            term = induce(tuple((x, truth(**x)) for x in data) * 4)
            for x in data:
                self.assertIs(evaluate(term, x), truth(**x))

    def test_action_value_learns_a_numeric_cut_and_distinct_branch_means(self):
        # Three repetitions are discovery, the final repetition is held out.
        samples = ((0, 1.25), (1, -.75), (0, .75), (1, -1.25))
        term = induce(tuple(({"probe.delta": x}, y) for x, y in samples) * 4)
        self.assertEqual(term, ("select", ("le", ("node", "probe.delta"), ("const", .5)),
                                ("const", 1.), ("const", -1.)))
        self.assertEqual(evaluate(term, {"probe.delta": .51}), -1.)
        self.assertEqual(evaluate(term, {"probe.delta": .5}), 1.)

    def test_comparing_nodes_and_boolean_inputs_can_route_numeric_values(self):
        samples = tuple(product((-2, 0, 2), repeat=2))
        rows = tuple(({"a": a, "b": b}, 1.75 if a <= b else -2.5) for a, b in samples)
        term = induce(rows * 4)
        self.assertEqual(evaluate(term, {"a": 7, "b": 7}), 1.75)
        self.assertEqual(evaluate(term, {"a": -13, "b": -14}), -2.5)
        term = induce(tuple(({"x": v}, 1 if v else -1) for v in (True, False) * 8))
        self.assertEqual(evaluate(term, {"x": False}), -1.)
        self.assertIsNone(evaluate(term, {}))

    def test_validation_can_reject_but_cannot_refit_or_rescue_a_runner_up(self):
        # Both inputs predict equally well on the prefix. Only b continues to do so.
        prefix = tuple(({"a": v, "b": v}, v) for v in (1, -1) * 6)
        suffix = tuple(({"a": -v, "b": v}, v) for v in (1, -1) * 2)
        self.assertIsNone(induce(prefix + suffix))
        self.assertIsNone(induce(prefix + (({}, 2),) * 4))
        self.assertIsNone(induce(tuple(({"a": i}, 8) for i in range(16))))

    def test_bounded_search_and_invalid_facts(self):
        rows = tuple(({"a": v}, 2 * v) for v in (1, -1) * 8)
        self.assertEqual(induce(rows, limit=1), ("node", "a"))
        self.assertEqual(induce(rows)[0], "add")
        self.assertIsNone(induce(rows[:3]))
        self.assertIsNone(induce(rows + (({"a": 1}, float("inf")),)))
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                induce(rows, limit=limit)
