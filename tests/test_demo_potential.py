"""Tests for the demonstration return-to-go potential."""
import unittest

import numpy as np


class DemoPotentialTests(unittest.TestCase):
    def test_return_to_go_and_clock_drop(self):
        from demo_potential import DemoPotential

        rows = []
        positions = [0.0, 1.0, 0.0, 1.0]
        for episode in range(2):
            for step, position in enumerate(positions):
                rows.append(dict(
                    episode=episode,
                    obs=np.asarray([position, 0.0, float(step)]),
                    signals=np.asarray(
                        [10.0, 0.0] if step == len(positions) - 1
                        else [0.0, 0.0]
                    ),
                ))
        potential = DemoPotential.fit_rows(
            rows, gamma=0.5, k=1, max_reference=16,
        )
        # Dim 0 alternates and is kept; the velocity and clock are monotone
        # (constant/clock) and are dropped.
        self.assertEqual(potential.keep_dims, (0,))
        self.assertAlmostEqual(float(potential.values[3]), 10.0, places=6)
        self.assertAlmostEqual(float(potential.values[2]), 5.0, places=6)
        self.assertAlmostEqual(float(potential.values[1]), 2.5, places=6)
        self.assertAlmostEqual(float(potential.values[0]), 1.25, places=6)
        penalties = potential.penalty(np.asarray([[1.0, 0.0, 0.0]]))
        self.assertLessEqual(float(penalties[0]), 0.0)

    def test_empty_demo_is_rejected(self):
        from demo_potential import DemoPotential

        with self.assertRaises(ValueError):
            DemoPotential.fit_rows([], gamma=0.99, k=3)


if __name__ == "__main__":
    unittest.main()
