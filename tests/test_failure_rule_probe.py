import random
import unittest

from probes.failure_rule_probe import FailureRuleLearner, apply_rule
from probes.reference_binding_probe import (
    IDS,
    NOVEL_PAIRS,
    SEEN_PAIRS,
    make_episode,
)


def episode_parts(seed, pair):
    tokens, answer, *_ = make_episode(
        random.Random(seed), SEEN_PAIRS, forced=pair,
    )
    sequence = [IDS[token] for token in tokens]
    answer_pos = len(sequence) - 2
    return sequence[:answer_pos], answer_pos, IDS[answer]


class FailureRuleProbeTests(unittest.TestCase):
    def test_one_failure_derives_a_reusable_pointer_rule(self):
        prefix, pos, actual = episode_parts(1, NOVEL_PAIRS[0])
        learner = FailureRuleLearner()
        rule = learner.observe_failure(prefix, pos, actual)
        self.assertIsNotNone(rule)
        self.assertEqual(apply_rule(prefix, pos, rule), actual)
        other_prefix, other_pos, other_actual = episode_parts(
            2, NOVEL_PAIRS[5],
        )
        self.assertEqual(
            apply_rule(other_prefix, other_pos, rule), other_actual,
        )

    def test_rule_abstains_without_a_repeated_anchor_or_on_ambiguity(self):
        self.assertIsNone(apply_rule([1, 2, 3, 4], 4, (-1, 1)))
        self.assertIsNone(apply_rule([1, 2, 1, 3, 1, 2], 6, (-2, 1)))


if __name__ == "__main__":
    unittest.main()
