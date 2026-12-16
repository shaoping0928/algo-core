import random
import unittest

from probes.reference_summary_probe import (
    NOVEL_PAIRS,
    SEEN_PAIRS,
    make_test,
    pointer_answer,
)


class ReferenceSummaryProbeTests(unittest.TestCase):
    def test_pointer_drills_from_summary_to_child_leaf(self):
        self.assertTrue(set(SEEN_PAIRS).isdisjoint(NOVEL_PAIRS))
        for pairs in (SEEN_PAIRS, NOVEL_PAIRS):
            data = make_test(7, pairs, 30)
            self.assertTrue(all(
                pointer_answer(episode) == answer
                for episode, answer, *_ in data
            ))

    def test_summary_membership_is_required(self):
        rng = random.Random(11)
        episode, answer, target, group = make_test(11, SEEN_PAIRS, 1)[0]
        self.assertEqual(pointer_answer(episode), answer)
        # Removing the focused child from its group breaks the pointer.
        changed = list(episode)
        ask = changed.index("ask")
        changed[ask + 2] = "e7" if target != "e7" else "e6"
        if changed[ask + 2] != target:
            self.assertIsNone(pointer_answer(changed))


if __name__ == "__main__":
    unittest.main()
