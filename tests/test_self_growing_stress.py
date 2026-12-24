"""Unit tests for v3.7 Stress Robustness: Observation-Noise Composites & Pure Noise Safety."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime


class TestSelfGrowingStress(unittest.TestCase):
    def test_recovers_depth_4_law_under_gaussian_observation_noise(self) -> None:
        """Under sigma=0.30 Gaussian noise, recovers y = x2*x5 + x7*x9 near theoretical MAE floor (~0.24)."""
        rng = np.random.default_rng(31)
        sigma = 0.30
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(12)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=64),
            stream="test_noisy_d4",
        )
        tail_errs = []
        for t in range(130):
            x = rng.uniform(-2.0, 2.0, size=12)
            true_y = float(x[2] * x[5] + x[7] * x[9])
            obs_y = true_y + float(rng.normal(0.0, sigma))
            f = rt.predict(x)
            rt.settle(f, obs_y)
            if t >= 100:
                # Measure error against TRUE noiseless law to verify genuine structural recovery!
                tail_errs.append(abs(f.formal_pred - true_y))
        self.assertLess(float(np.mean(tail_errs)), 0.15)

    def test_noise_robust_threshold_still_rejects_pure_noise(self) -> None:
        rng = np.random.default_rng(88)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(16)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=60),
            stream="test_pure_noise_v37",
        )
        for _ in range(130):
            x = rng.uniform(-2.0, 2.0, size=16)
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x)
            rt.settle(f, y)
        active = [be for be in rt.store.bound_exprs.values() if be.status == "active"]
        self.assertEqual(len(active), 0)


if __name__ == "__main__":
    unittest.main()
