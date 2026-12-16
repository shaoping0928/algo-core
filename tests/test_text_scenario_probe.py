import unittest

from probes.text_scenario_suite import (
    SCENARIOS,
    build_scenario_data,
    generate_tokens,
)


class TextScenarioSuiteTests(unittest.TestCase):
    def test_scenarios_are_deterministic_and_distinct(self):
        corpora = {}
        for name in SCENARIOS:
            first = generate_tokens(name, 7, 400)
            second = generate_tokens(name, 7, 400)
            other_seed = generate_tokens(name, 17, 400)
            self.assertEqual(first, second)
            self.assertNotEqual(first, other_seed)
            self.assertEqual(len(first), 400)
            self.assertGreater(len(set(first)), 8)
            corpora[name] = tuple(first)
        self.assertEqual(len(set(corpora.values())), len(SCENARIOS))

    def test_split_and_vocabulary_are_bounded(self):
        vocab, train, dev = build_scenario_data(
            "sql_queries", 7, 300, 128, 2, 64,
        )
        self.assertEqual(vocab[0], "<UNK>")
        self.assertLessEqual(len(vocab), 128)
        self.assertEqual(len(train), 300)
        self.assertEqual(len(dev), 2)
        self.assertTrue(all(len(stream) == 64 for stream in dev))
        self.assertTrue(all(0 <= int(token) < len(vocab) for token in train))
