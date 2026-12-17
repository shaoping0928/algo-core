import random
import unittest

from core.arch import PointerRule, ReferenceRuleController, resolve_rule
from probes.failure_tree_probe import replay_prefix
from probes.reference_tree_probe import IDS, SEEN_PAIRS, make_episode


def parts_with_level(level):
    for seed in range(1, 200):
        episode, answer, target, found = make_episode(
            random.Random(seed), SEEN_PAIRS,
        )
        if found != level:
            continue
        sequence = [IDS[token] for token in episode]
        answer_pos = len(sequence) - 2
        return sequence[:answer_pos], answer_pos, IDS[answer]
    raise AssertionError(f"no episode with level {level}")


class FailureTreeProbeTests(unittest.TestCase):
    def test_failure_rule_expands_focused_summary_and_survives_restore(self):
        controller = ReferenceRuleController(window=8)
        prefix, _, actual = parts_with_level("group")
        context = tuple(prefix)
        replay_prefix(controller, prefix)
        self.assertEqual(len(controller.tree.records()), 2)
        self.assertEqual(controller.select(context), (None, None))

        observation = controller.observe_result(context, actual, prediction=-1)
        self.assertEqual(observation.mode, "single")
        self.assertEqual(observation.proposed, (PointerRule(-3, 2),))
        self.assertTrue(observation.updated)
        rule = observation.proposed[0]
        self.assertEqual(controller.select(context), (actual, rule))

        root_prefix, _, root_actual = parts_with_level("root")
        replay_prefix(controller, root_prefix)
        self.assertEqual(len(controller.tree.records()), 4)
        self.assertEqual(
            controller.select(tuple(root_prefix)), (root_actual, rule),
        )

        leaf_prefix, _, leaf_actual = parts_with_level("leaf")
        replay_prefix(controller, leaf_prefix)
        self.assertEqual(len(controller.tree.records()), 1)
        self.assertEqual(
            controller.select(tuple(leaf_prefix)), (leaf_actual, rule),
        )

    def test_tree_rule_abstains_on_ambiguous_anchor(self):
        controller = ReferenceRuleController(window=8)
        prefix, _, actual = parts_with_level("root")
        context = tuple(prefix)
        replay_prefix(controller, prefix)
        self.assertEqual(
            resolve_rule(
                context, controller.tree.records(), PointerRule(-3, 2),
            ),
            actual,
        )
        # "=" occurs in every leaf; the following value is not unique.
        self.assertIsNone(resolve_rule(
            context, controller.tree.records(), PointerRule(-2, 1),
        ))


if __name__ == "__main__":
    unittest.main()
