import unittest

from stage_exit_kernel import CENSORED, EXIT, STAY, TERMINAL, StageExitKernel


class StageExitKernelTests(unittest.TestCase):
    def test_order_support_and_censoring(self):
        kernel = StageExitKernel(3, 2, max_prefix=2, min_episodes=2, max_window=4).fit(
            [0] * 6, [[0, 1], [0, 1], [1, 0], [1, 0], [0, 0], [0, 0]],
            [10, 11, 20, 21, 10, 10], [1, 1, 2, -1, 1, 1], [3] * 6,
            [EXIT, EXIT, EXIT, CENSORED, EXIT, EXIT],
        )
        self.assertEqual(kernel.predict(0, (0, 1), 4).destination, {1: 1.0})
        self.assertEqual(kernel.predict(0, (1, 0), 2).destination, {STAY: 1.0})
        self.assertEqual(kernel.predict(0, (1, 0), 4).destination, {2: 0.5})
        self.assertEqual(kernel.predict(0, (1, 0), 4).unknown, 0.5)
        self.assertEqual(kernel.predict(0, (0, 0), 4).unknown, 1.0)

    def test_early_terminal_survives_longer_prefix_conditioning(self):
        kernel = StageExitKernel(2, 2, max_prefix=2, min_episodes=2, max_window=4).fit(
            [0] * 4, [[1, 0]] * 4, [0, 1, 2, 3], [-1, -1, 1, 1],
            [1, 1, 3, 3], [TERMINAL, TERMINAL, EXIT, EXIT],
            feedback=[-1.0, -1.0, 3.0, 3.0],
        )
        estimate = kernel.predict(0, (1, 0), 4)
        self.assertEqual(estimate.terminal, 0.5)
        self.assertEqual(estimate.destination, {1: 0.5})
        self.assertEqual(estimate.unknown, 0)
        self.assertEqual(estimate.feedback_mass, 1.0)
        self.assertEqual(estimate.feedback_sum, 1.0)
        unsupported = kernel.predict(0, (1, 1), 4)
        self.assertEqual(unsupported.terminal, 0.5)
        self.assertEqual(unsupported.unknown, 0.5)
