import random
import unittest

from probes.reference_tree_probe import (
    NOVEL_PAIRS,
    SEEN_PAIRS,
    make_episode,
    make_test,
    pointer_answer,
)


class ReferenceTreeProbeTests(unittest.TestCase):
    def test_pointer_restores_named_handle_across_focus_overwrite(self):
        self.assertTrue(set(SEEN_PAIRS).isdisjoint(NOVEL_PAIRS))
        for pairs in (SEEN_PAIRS, NOVEL_PAIRS):
            data = make_test(7, pairs, 30)
            self.assertTrue(all(
                pointer_answer(episode) == answer
                for episode, answer, *_ in data
            ))

    def test_leaf_group_and_root_levels_are_all_covered(self):
        rng = random.Random(11)
        levels = {make_episode(rng, SEEN_PAIRS)[3] for _ in range(40)}
        self.assertEqual(levels, {"leaf", "group", "root"})

    def test_query_outside_focused_subtree_is_unresolved(self):
        rng = random.Random(12)
        episode, answer, target, level = next(
            item for item in (
                make_episode(rng, SEEN_PAIRS) for _ in range(100)
            ) if item[3] == "group"
        )
        changed = list(episode)
        ask = changed.index("ask")
        changed[ask + 2] = "e7" if target != "e7" else "e6"
        self.assertIsNone(pointer_answer(changed))


if __name__ == "__main__":
    unittest.main()
