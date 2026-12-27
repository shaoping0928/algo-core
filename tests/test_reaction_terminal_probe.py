"""Controls for the terminal-only node reaction experiment."""
import unittest

import numpy as np

from core.self_growing.v4.branch_routing import screen_partitions
from probes.self_growing.reaction_terminal import SWITCH, features, permuted_screen, stream, target


class TestReactionTerminalProbe(unittest.TestCase):
    def test_only_feedback_changes_on_reversal(self):
        full = list(stream(30, False, False))
        other = list(stream(30, False, True))
        hidden = list(stream(30, True, False))
        for i, ((x, y), (same, opposite), (masked, label)) in enumerate(zip(full, other, hidden)):
            np.testing.assert_array_equal(x, same)
            np.testing.assert_array_equal(x[:2], masked[:2])
            self.assertNotEqual(x[2], masked[2])
            self.assertAlmostEqual(y + opposite, 2. * x[0])
            self.assertEqual(y, target(x, i >= SWITCH))
            self.assertEqual(y, label)

    def test_diagnostic_short_list_is_nested_in_unprivileged_pool(self):
        for seed in (20, 35):
            pool = features("pool", seed)
            self.assertEqual(pool, features("conditional", seed))
            self.assertEqual(pool, features("conditional_hidden", seed))
            self.assertEqual(pool, features("permuted", seed))
            self.assertEqual(pool, features("adopted", seed))
            self.assertEqual(pool, features("adopted_hidden", seed))
            self.assertEqual(len(pool), len({expr.canonical_key() for expr in pool.values()}))
            self.assertLess(set(features("taps", seed).values()), set(pool.values()))
            self.assertFalse(features("raw", seed))

    def test_gate_can_be_uncorrelated_with_outcome(self):
        # Both value channels are balanced in each context. Only which is right changes.
        left = np.tile([-3., -3., 3., 3.], 8)
        right = np.tile([-3., 3., -3., 3.], 8)
        clue = np.repeat([-1., 1.], 16)
        y = np.where(clue < 0., left, right)
        self.assertEqual(float(clue @ y), 0.)
        mat = {"u": left, "v": right, "z": clue}
        self.assertEqual(screen_partitions(mat, mat, y, 5)[0].gate, "z")
        self.assertIsNone(screen_partitions(mat, mat, left, 5)[0])

    def test_permuted_screen_preserves_inputs_and_leaf_losses(self):
        mat = {"lo": np.full(20, -1.), "hi": np.ones(20),
               "gate": np.repeat([-2., 2.], 10)}
        y = np.sign(mat["gate"])
        originals = {name: arr.copy() for name, arr in mat.items()}

        class Interleave:
            def permutation(self, n):
                return np.arange(n).reshape(2, -1).T.ravel()

        self.assertEqual(screen_partitions(mat, mat, y, 5)[0].gate, "gate")
        self.assertIsNone(permuted_screen(Interleave())(mat, mat, y, 5)[0])
        for name, arr in mat.items():
            np.testing.assert_array_equal(arr, originals[name])
        np.testing.assert_array_equal(y, np.sign(originals["gate"]))
