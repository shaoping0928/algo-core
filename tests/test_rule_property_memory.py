"""The property probe must not see a future distinguishing example at discovery."""
from copy import deepcopy
import unittest

import numpy as np

from core.arch.memory_nodes import MemoryGraph
from core.arch.world_rules import WorldRuleBank
from probes.rule_property_memory import choose, first_difference, rebind


def example_graph():
    graph = MemoryGraph()
    child = ("sub", "x0", "x1")
    a = graph.add("rule", value=dict(dim=1, coord=0, term=child))
    b = graph.add("rule", value=dict(source=("first", 1), term=("add", child, "x2")))
    a.links.append(("extension:0", b.id))
    return graph


def prefix(baseline):
    bank = WorldRuleBank(2, review=True)
    facts = []
    for i in range(32):
        x = [float(i + 5), 1., float(i), .5]
        a = i % 2
        b = np.array([[baseline, 0.]])
        facts.append(dict(x=x+[float(a)], b=b[0].tolist()))
        bank.apply(np.array([x]), [a], b, learn=True)
        bank.settle([5.+a, 0.])
    return bank.learners[0], facts


class PropertyMemoryTests(unittest.TestCase):
    def test_rebind_roles_preserves_repeats_and_rejects_unknown_columns(self):
        term = ("add", ("sub", "x1", "x3"), ("mul", "x1", "x4"))
        self.assertEqual(rebind(term, 2, 1, 4, 2),
                         ("add", ("sub", "x2", "x6"), ("mul", "x2", "x8")))
        with self.assertRaises(ValueError):
            rebind(term, 2, 0, 4, 2)

    def test_no_extension_if_child_cannot_improve_background(self):
        learner, _ = prefix(5.)
        self.assertEqual(choose(example_graph(), 2, learner), (None, 1, 0))

    def test_equal_traces_keep_distinct_expressions_without_credit(self):
        learner, facts = prefix(0.)
        before = deepcopy(learner.expressions)
        candidate, _, _ = choose(example_graph(), 2, learner)
        self.assertEqual(candidate["loss"], 0.)
        # Both the constant multiplier and squaring a binary input agree.
        self.assertCountEqual(candidate["ties"], [
            ("add", ("sub", "x0", "x2"), ("mul", "x1", "x4")),
            ("add", ("sub", "x0", "x2"), ("mul", "x4", "x4"))])
        self.assertIsNone(first_difference(candidate, facts, 0))
        facts.append(dict(x=[4., -1., 1., .5, 1.], b=[0., 0.]))
        self.assertEqual(first_difference(candidate, facts, 0), 33)
        self.assertEqual(learner.expressions, before)
        self.assertEqual(learner.feedback_count, 0)
