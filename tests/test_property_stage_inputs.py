"""Stage entry roots reach rule proposals only after independent validation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (ConceptGraph, Signal, SystemConfig, Transition,
                       WindowMemory, build_search_system)
from core.arch.conditional_transition import MAX_SHARED
from core.arch.rule_numeric import numeric_values
from core.arch.stage_entry import StageEntryShadow
from tests.test_arch_stage_entry import history


class StageRuleInputTests(unittest.TestCase):
    def test_qualified_history_root_reaches_next_search_without_a_free_column(self):
        graph = ConceptGraph()
        a, b = [graph.add("gt", graph.add("input", value=i), graph.add("const", value=.5))
                for i in (3, 4)]
        root = graph.add("xor", a, b)
        graph.roots = [root]

        def propose(*args, on_pool):
            # The frame predictor deliberately selects no roots. Let the real
            # stage learner fit and validate the only available expression.
            on_pool(graph)
            return []

        for slots in (0, 1):
            with self.subTest(slots=slots):
                system = build_search_system(
                    lambda seed: SimpleNamespace(obs_dim=3, action_space=(0, 1)),
                    SystemConfig(stage_entry_shadow=True), memory=WindowMemory(3, 2),
                    stage_search=True, concept_growth=True, shared_concept_slots=slots,
                    residual_rules=True, world_rule_properties=True, drop_terminal=False,
                    node_circuit_gpu=False, n_trees=2, ensemble_rounds=1)
                if slots:
                    old = ConceptGraph()
                    old.roots = [old.add("mul", old.add("input", value=0), old.add("input", value=1))]
                    system.node_bank.register_concepts(old, 3, "frame")
                columns = tuple(system.node_bank.derived_nodes)
                tree = system.experience_tree
                bank = system.world.rule_bank
                for first in (0, 20, 40):
                    bridge = history(first, tree, reverse=first == 40)
                    system.stage_bridge = bridge
                    rows = [Transition(np.asarray(f.before), f.action, np.asarray(f.after),
                                       Signal(done=f.done), f.episode, f.step) for f in tree.frames]
                    with patch.object(bridge, "fit"), patch("core.arch.concepts._propose", propose):
                        encoded = system.fit(rows)
                    roots = {c.revision: c.term for c in bank.properties.concepts}
                    self.assertEqual(root in roots, first == 20)
                    self.assertEqual(tuple(system.node_bank.derived_nodes), columns)
                    self.assertEqual(len(columns), slots)
                    self.assertFalse(bank.properties.bindings)
                    self.assertTrue(all(m.clock == 0 for m in bank.learners))
                    if first == 20:
                        states = np.stack([r.state.as_array() for r in encoded])
                        x = system.world.concept_inputs(states)
                        values = numeric_values(roots[root], x.T, np.zeros(len(x)))
                        np.testing.assert_array_equal(values, graph.columns(x)[:, 0])
                        self.assertTrue(values.any())
                        self.assertFalse(values[::4].any())  # no history across episodes

    def test_filter_layout_qualification_previous_passage_actions_and_capacity(self):
        shadow = StageEntryShadow()
        graph = ConceptGraph()
        x = graph.add("input", value=4)
        pred = graph.add("gt", x, graph.add("const", value=0))
        unsafe = [graph.add("xor", pred, graph.add("action", value=1)),
                  graph.add("sub", x, graph.add("input", value=6))]
        valid = [graph.add("add", x, graph.add("const", value=i)) for i in range(MAX_SHARED+3)]
        graph.roots = unsafe + valid
        # valid[0] was selected only as a previous-passage median. valid[1]
        # was never qualified. Both would fit in the observation window.
        forecasts = {i: SimpleNamespace(expanded=SimpleNamespace(
            column=12+i+(len(graph.roots) if i == 2 else 0))) for i in range(len(graph.roots))}
        shadow.checking = SimpleNamespace(graph=graph, lag=1, forecasts=forecasts,
                                          detector=SimpleNamespace(_obs_dim=3))
        shadow.qualified = set(forecasts) - {3}
        self.assertIsNone(shadow.qualified_rule_inputs(2, 2))
        self.assertIsNone(shadow.qualified_rule_inputs(3, 2))
        self.assertEqual(shadow.qualified_rule_inputs(3, 1).roots, valid[2:2+MAX_SHARED])


if __name__ == "__main__":
    unittest.main()
