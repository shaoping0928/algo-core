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

    def test_actions_are_not_needed(self):
        from demo_potential import DemoPotential

        rows = []
        for episode in range(3):
            for step in range(5):
                rows.append(dict(
                    episode=episode,
                    obs=np.asarray([float(step), float(step % 2)]),
                    signals=np.asarray([1.0 if step == 4 else 0.0, 0.0]),
                    history=np.asarray([float(step % 3)]),
                    next_obs=np.asarray([float(step + 1), 0.0]),
                    done=step == 4,
                ))
        full = DemoPotential.fit_rows(rows, gamma=0.9, k=3)
        observation_only = DemoPotential.fit_rows(
            [
                {key: row[key] for key in ("episode", "obs", "signals")}
                for row in rows
            ],
            gamma=0.9,
            k=3,
        )
        states = np.asarray([row["obs"] for row in rows], dtype=float)
        np.testing.assert_allclose(
            full(states), observation_only(states), atol=0.0, rtol=0.0,
        )

    def test_empty_demo_is_rejected(self):
        from demo_potential import DemoPotential

        with self.assertRaises(ValueError):
            DemoPotential.fit_rows([], gamma=0.99, k=3)


if __name__ == "__main__":
    unittest.main()
