"""Regression checks for causal memory keys and matched evaluation masks."""
import unittest

import numpy as np

from dialogue_long_turns import mixed_dialogue
from memory_code_knn import build_graph, evaluate, key_matrix, memory_distribution
from memory_node_retrieval import (
    COLORS, VOCAB, dialogue, focus_key, memory_prefix, prompt,
)
from memory_readout_dialogue import query_keys
from recall_trigger_dialogue import prompt_nll, softmax


class MemoryProbeTests(unittest.TestCase):
    def test_softmax_and_prompt_nll_are_per_step(self):
        logits = np.array([[1001., 1002.], [-200., -199.]])
        np.testing.assert_allclose(softmax(logits).sum(axis=-1), 1.)
        np.testing.assert_allclose(softmax(logits)[0], softmax(logits[1]))

        class UniformModel:
            encoder = type("Encoder", (), {"vocab": {"a": 1}})

            def _rollout_circuit_window_cpu(self, ids):
                return ids, None

            def _batch_logits(self, inputs):
                return np.zeros((len(inputs), 3))

        for size in (2, 16, 256):
            self.assertAlmostEqual(prompt_nll(UniformModel(), ["a"] * size), np.log(3))

    def test_unknown_targets_are_neither_votes_nor_scored(self):
        hidden = np.eye(3)
        targets = np.array([0, 1, 2])
        graph = build_graph(hidden, hidden, targets, stride=1)
        keys, labels = key_matrix(graph, "hidden")
        np.testing.assert_array_equal(labels, [1, 2])
        # Fewer eligible records than requested neighbours.
        memory = memory_distribution(hidden, keys, labels, 3, 16, 0.1)
        np.testing.assert_allclose(memory.sum(axis=1), 1.)
        np.testing.assert_array_equal(memory[:, 0], 0.)
        model = np.array([[0., 0., 1.], [.2, .7, .1], [.2, .1, .7]])
        rows = evaluate(model, memory, targets, [0., .4])
        self.assertEqual(rows, evaluate(model[1:], memory[1:], targets[1:], [0., .4]))
        self.assertAlmostEqual(rows[0][1], -np.log(.7))
        self.assertEqual(rows[0][2], 1.)
        with self.assertRaises(ValueError):
            evaluate(model, memory, np.zeros(3, dtype=int), [.4])

    def test_memory_and_query_ignore_answer_turn(self):
        for make in (dialogue, mixed_dialogue):
            turns = make("red", distractors=("blue",), filler=3, target_slot=0)
            prefix = memory_prefix(turns)
            queries = query_keys(turns, "canonical")
            self.assertNotIn("?", prefix)
            self.assertEqual(prefix.count("red"), 1)
            turns[-3] = ["B", ":", "i", "like", "green", "."]
            self.assertEqual(memory_prefix(turns), prefix)
            for name, key in query_keys(turns, "canonical").items():
                np.testing.assert_array_equal(key, queries[name])

    def test_focus_is_symbol_pairs_and_last_colour_is_not_the_target_rule(self):
        for slot in (0, 1, 2):
            turns = dialogue("red", distractors=("blue", "green"), target_slot=slot)
            tokens = prompt(turns, "canonical")
            colours = [t for t in tokens if t in COLORS]
            self.assertEqual(colours[slot], "red")
            self.assertEqual(colours[-1] == "red", slot == 2)
            pairs = focus_key(tokens).reshape(len(VOCAB), len(VOCAB))
            expected = {(VOCAB.index(a), VOCAB.index(b))
                        for a, b in zip(tokens, tokens[1:])}
            self.assertEqual(set(zip(*np.nonzero(pairs))), expected)


if __name__ == "__main__":
    unittest.main()
