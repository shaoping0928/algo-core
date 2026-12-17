import unittest

from core.arch import (
    FailureDrivenPointerRules,
    MemoryGraph,
    MemoryRuntime,
    OperationCandidate,
    PointerRule,
    ReferenceRuleController,
    ReferenceTreeMemory,
    RuleObservation,
    resolve_rule,
)


class PointerRuleTests(unittest.TestCase):
    def test_rule_validates_relative_offsets(self):
        rule = PointerRule(-3, 2)
        self.assertEqual((rule.query_offset, rule.memory_offset), (-3, 2))
        self.assertEqual(PointerRule(-1, -2).memory_offset, -2)
        for args in ((0, 1), (-1, 1.5), (True, 1), (-1, False)):
            with self.assertRaises(ValueError):
                PointerRule(*args)
        with self.assertRaises(TypeError):
            resolve_rule([1], [(1, 2)], (-1, 1))

    def test_resolve_abstains_on_ambiguity_and_bounds(self):
        self.assertEqual(resolve_rule([4, 9], [(9, 8)], PointerRule(-1, 1)), 8)
        self.assertIsNone(resolve_rule(
            [9], [(0, 9, 1), (0, 9, 2)], PointerRule(-1, 1),
        ))
        self.assertIsNone(resolve_rule([9], [(9,)], PointerRule(-1, 1)))
        self.assertIsNone(resolve_rule([], [(9, 8)], PointerRule(-1, 1)))
        self.assertIsNone(resolve_rule([1, 9], [(7, 8)], PointerRule(-1, 1)))


class ReferenceTreeMemoryTests(unittest.TestCase):
    @staticmethod
    def make_tree(controller):
        leaf_a = controller.remember_leaf((10, 1, 11, 7, 12))
        leaf_b = controller.remember_leaf((10, 2, 11, 8, 12))
        leaf_c = controller.remember_leaf((10, 3, 11, 9, 12))
        group = controller.group((leaf_a, leaf_b))
        root = controller.group((group, leaf_c))
        return leaf_a, leaf_b, leaf_c, group, root

    def test_focus_restores_named_handle_and_uses_runtime(self):
        controller = ReferenceRuleController()
        leaf_a, leaf_b, leaf_c, group, root = self.make_tree(controller)
        self.assertIs(controller.runtime.store, controller.tree.graph)
        self.assertEqual(
            controller.tree.graph.get(group).children, [leaf_a, leaf_b],
        )
        controller.keep(("h", 0), root)
        self.assertEqual(controller.runtime.last_outcome.operation.kind, "keep")
        controller.keep(("h", 1), leaf_b)

        controller.focus(("h", 1))
        self.assertEqual(controller.tree.focused_record(), leaf_b)
        self.assertEqual(controller.runtime.retained(), (leaf_b,))
        self.assertEqual(
            controller.runtime.last_outcome.operation,
            OperationCandidate("load", (), 1, scope="store"),
        )
        self.assertEqual(
            controller.tree.records(), ((10, 2, 11, 8, 12),),
        )

        controller.focus(("h", 0))
        self.assertEqual(controller.tree.focused_record(), root)
        self.assertEqual(controller.runtime.retained(), (root,))
        self.assertEqual(len(controller.tree.records()), 3)

        # The one-slot working set was overwritten, but the named handle
        # restores the leaf without rebuilding any tree node.
        controller.focus(("h", 1))
        self.assertEqual(controller.tree.focused_record(), leaf_b)
        self.assertEqual(controller.tree.graph.get(leaf_b).value["sequence"],
                         (10, 2, 11, 8, 12))

    def test_custom_content_and_runtime_store_attachment(self):
        store = MemoryGraph()
        runtime = MemoryRuntime(1, store=store)
        tree = ReferenceTreeMemory(
            runtime, content=lambda node: node.value.get("note", ()),
        )
        self.assertIs(tree.graph, store)
        outcome = runtime.remember("leaf", value={"note": (4, 5, 6)})
        tree.focus(outcome.record)
        self.assertEqual(tree.records(), ((4, 5, 6),))

    def test_named_table_is_bounded_and_episode_reset_keeps_store(self):
        controller = ReferenceRuleController(max_named=2)
        leaf_a, leaf_b, leaf_c, group, root = self.make_tree(controller)
        controller.keep("a", leaf_a)
        controller.keep("b", leaf_b)
        controller.keep("c", root)
        self.assertEqual(set(controller.tree.named), {"b", "c"})
        with self.assertRaises(KeyError):
            controller.focus("a")

        size = len(controller.tree.graph)
        controller.begin_episode()
        self.assertEqual(controller.tree.named, {})
        self.assertIsNone(controller.tree.focus_id)
        self.assertEqual(controller.runtime.retained(), ())
        self.assertIsNone(controller.runtime.last_outcome)
        self.assertEqual(len(controller.tree.graph), size)
        self.assertEqual(controller.tree.records(), ())

        # Direct node identity survives the working-set reset.
        controller.focus(root)
        self.assertEqual(controller.tree.focused_record(), root)
        self.assertEqual(len(controller.tree.records()), 3)

    def test_group_validation_does_not_leave_orphans(self):
        controller = ReferenceRuleController()
        leaf = controller.remember_leaf((1, 2, 3))
        graph = controller.tree.graph
        before = len(graph)
        with self.assertRaises(ValueError):
            controller.group(())
        with self.assertRaises(ValueError):
            controller.group((leaf, leaf))
        with self.assertRaises(KeyError):
            controller.group((999,))
        inactive = graph.add("leaf", value={"sequence": ()})
        inactive.active = False
        after_inactive = len(graph)
        with self.assertRaises(ValueError):
            controller.group((inactive.id,))
        self.assertEqual(len(graph), after_inactive)
        self.assertEqual(after_inactive, before + 1)

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            ReferenceRuleController(max_named=0)
        with self.assertRaises(ValueError):
            ReferenceRuleController(window=0)
        with self.assertRaises(ValueError):
            ReferenceRuleController(max_rules=0)
        with self.assertRaises(TypeError):
            ReferenceTreeMemory(runtime=object())
        with self.assertRaises(TypeError):
            ReferenceTreeMemory(content=3)


class FailureDrivenPointerRuleTests(unittest.TestCase):
    @staticmethod
    def make_tree(controller):
        leaf_a = controller.remember_leaf((10, 1, 11, 7, 12))
        leaf_b = controller.remember_leaf((10, 2, 11, 8, 12))
        leaf_c = controller.remember_leaf((10, 3, 11, 9, 12))
        group = controller.group((leaf_a, leaf_b))
        root = controller.group((group, leaf_c))
        return leaf_a, leaf_b, leaf_c, group, root

    def test_failure_derives_relative_rule_reused_across_tree_levels(self):
        controller = ReferenceRuleController(window=8)
        leaf_a, leaf_b, leaf_c, group, root = self.make_tree(controller)
        controller.focus(root)
        context = (70, 1, 71, 72)  # anchor token 1 sits at offset -3
        observation = controller.observe_result(context, 7, prediction=999)
        self.assertEqual(observation.mode, "single")
        self.assertEqual(observation.proposed, (PointerRule(-3, 2),))
        self.assertTrue(observation.updated)
        self.assertEqual(observation.reason, "derived")
        rule = observation.proposed[0]
        self.assertEqual(controller.rules.failures, 1)
        self.assertEqual(controller.rules.derived_count, 1)
        self.assertEqual(controller.select(context), (7, rule))

        controller.focus(group)
        self.assertEqual(
            controller.select((70, 2, 71, 72)), (8, rule),
        )
        controller.focus(leaf_a)
        self.assertEqual(
            controller.select(context), (7, rule),
        )

        # New episode, new subtree, new fillers: the relative rule transfers
        # without any stored entity-value pair.
        controller.begin_episode()
        fresh = controller.remember_leaf((210, 41, 211, 77, 212))
        controller.focus(fresh)
        self.assertEqual(
            controller.select((70, 41, 71, 72)), (77, rule),
        )

    def test_observe_result_ignores_success_and_replaces_wrong_rule(self):
        controller = ReferenceRuleController()
        leaf = controller.remember_leaf((10, 20, 30, 40))
        controller.focus(leaf)
        context = (10,)
        observation = controller.observe_result(context, 30, prediction=-1)
        self.assertEqual(observation.proposed, (PointerRule(-1, 2),))
        rule = observation.proposed[0]
        matched = controller.observe_result(
            context, 30, prediction=30, rule=rule,
        )
        self.assertEqual(matched, RuleObservation("single", (), 0, False, "matched"))
        self.assertEqual(controller.rules.failures, 1)
        self.assertEqual(controller.rules.rules, [rule])

        replaced = controller.observe_result(
            context, 20, prediction=30, rule=rule,
        )
        self.assertEqual(replaced.proposed, (PointerRule(-1, 1),))
        self.assertTrue(replaced.updated)
        replacement = replaced.proposed[0]
        self.assertEqual(controller.rules.rules, [replacement])
        self.assertEqual(controller.rules.failures, 2)
        self.assertEqual(controller.rules.derived_count, 2)
        self.assertEqual(controller.select(context), (20, replacement))

    def test_rule_observation_validates_and_observe_failure_unifies(self):
        with self.assertRaises(ValueError):
            RuleObservation("bad")
        with self.assertRaises(ValueError):
            RuleObservation("single", (), -1)
        with self.assertRaises(ValueError):
            RuleObservation("single", (), 0, updated=1)
        controller = ReferenceRuleController()
        leaf = controller.remember_leaf((10, 20, 30, 40))
        controller.focus(leaf)
        observation = controller.observe_failure((10,), 20)
        self.assertEqual(
            observation,
            RuleObservation("single", (PointerRule(-1, 1),), 0, True, "derived"),
        )

    def test_rules_abstain_on_conflict_and_bound_rule_table(self):
        rules = FailureDrivenPointerRules(window=2, max_rules=1)
        first = rules.observe_failure([10], 20, [(10, 20, 30)])
        self.assertEqual(first, PointerRule(-1, 1))
        second = rules.observe_failure([10], 30, [(10, 20, 30)])
        self.assertEqual(second, PointerRule(-1, 2))
        self.assertEqual(rules.rules, [second])
        self.assertIsNone(rules.observe_failure([99], 55, [(10, 20)]))
        self.assertEqual(rules.failures, 3)

        conflicting = FailureDrivenPointerRules()
        conflicting.rules = [PointerRule(-1, 1), PointerRule(-1, 2)]
        self.assertIsNone(conflicting.predict([10], [(10, 20, 30)]))
        self.assertEqual(conflicting.select([10], [(10, 20, 30)]),
                         (None, None))

    def test_focus_record_lost_when_working_set_reset(self):
        controller = ReferenceRuleController()
        leaf_a, leaf_b, leaf_c, group, root = self.make_tree(controller)
        controller.keep("root", root)
        controller.focus(root)
        controller.runtime.clear()
        self.assertIsNone(controller.tree.focused_record())
        self.assertEqual(controller.tree.records(), ())
        controller.focus("root")
        self.assertEqual(len(controller.tree.records()), 3)


if __name__ == "__main__":
    unittest.main()
