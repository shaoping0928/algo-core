"""Unit tests for v3.9 MemoryStudyGate (causal signed-error learnability veto & post-noise reopen)."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime


class TestSelfGrowingMemoryGate(unittest.TestCase):
    def test_memory_gate_breaks_irreversible_noop_after_pure_noise(self) -> None:
        """Pure Noise (120 steps -> NOOP_STOP) followed by brand-new learnable law (100 steps):
        MemoryStudyGate detects positive recall_gain, re-opens exploration, and solves the new law!
        """
        rng = np.random.default_rng(41)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_memory_study_gate=True,
                top_k_operands=8,
                history_window=56,
                min_facts_to_study=16,
            ),
            stream="test_v39_reopen",
        )
        # Phase 1: 120 steps of pure unlearnable noise -> stops
        for _ in range(120):
            x = rng.uniform(-2.0, 2.0, size=10)
            rt.settle(rt.predict(x), float(rng.normal(0.0, 2.0)))
        self.assertEqual(len(rt.store.active_exprs()), 0)

        # Phase 2: Brand-new learnable nonlinear law (NOT in archive!)
        tail_errs = []
        for t in range(100):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[2] * x[3] + x[4])
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 75:
                tail_errs.append(abs(f.formal_pred - y))

        self.assertIsNotNone(rt.memory_gate)
        self.assertGreaterEqual(rt.memory_gate.total_reopens, 1)
        self.assertLess(float(np.mean(tail_errs)), 0.05)

    def test_memory_gate_slashes_pure_noise_cost_with_zero_false_promotions(self) -> None:
        """On pure noise, MemoryStudyGate vetoes wasteful studies so total cost (incl. gate cost) is strictly lower."""
        costs = {}
        for gated in (False, True):
            rng = np.random.default_rng(73)
            rt = SelfGrowingRuntime(
                [f"x{i}" for i in range(10)],
                kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
                growth_config=GrowthConfig(enable_memory_study_gate=gated, top_k_operands=8),
                stream=f"test_v39_noise_{gated}",
            )
            for _ in range(140):
                x = rng.uniform(-2.0, 2.0, size=10)
                rt.settle(rt.predict(x), float(rng.normal(0.0, 2.0)))
            self.assertEqual(len(rt.store.active_exprs()), 0)
            costs[gated] = rt.kernel.total_cost_spent
            if gated:
                self.assertGreaterEqual(rt.memory_gate.total_vetoes, 1)
        self.assertLess(costs[True], costs[False])

    def test_memory_gate_allows_immediate_learnable_law(self) -> None:
        rng = np.random.default_rng(17)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_memory_study_gate=True, top_k_operands=8),
            stream="test_v39_learnable",
        )
        tail_errs = []
        for t in range(90):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[0] * x[1] + x[2])
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 65:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)


if __name__ == "__main__":
    unittest.main()
