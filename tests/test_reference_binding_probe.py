import unittest

from probes.reference_binding_probe import (
    NOVEL_PAIRS,
    SEEN_PAIRS,
    make_episode,
    make_test,
    pointer_answer,
)


class ReferenceBindingProbeTests(unittest.TestCase):
    def test_splits_are_disjoint_and_pointer_resolves_both(self):
        self.assertTrue(set(SEEN_PAIRS).isdisjoint(NOVEL_PAIRS))
        for pairs in (SEEN_PAIRS, NOVEL_PAIRS):
            data = make_test(7, pairs, 40)
            self.assertTrue(all(
                pointer_answer(episode) == answer
                for episode, answer, *_ in data
            ))

    def test_episode_generation_is_deterministic(self):
        first = make_episode(__import__("random").Random(11), SEEN_PAIRS)
        second = make_episode(__import__("random").Random(11), SEEN_PAIRS)
        self.assertEqual(first, second)
        episode, answer, focused, facts = first
        self.assertEqual(pointer_answer(episode), answer)
        self.assertIn((focused, answer), facts)
