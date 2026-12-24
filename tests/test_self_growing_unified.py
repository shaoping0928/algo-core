"""Unit tests for v3.5 UnifiedHybridRuntime (Cross-Modal Continuous + Discrete) & Calibrated Arbitration."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    SymbolicConfig,
    SymbolicPointerRule,
    SymbolicSelfGrowingRuntime,
    UnifiedHybridRuntime,
)


class TestSelfGrowingUnified(unittest.TestCase):
    def test_cross_modal_piecewise_law_discovery(self) -> None:
        """Discovers if(mode=='A' ? x1*x2 + x3 : sq(x4) - x5) among 8 numeric & 3 discrete distractors."""
        rng = np.random.default_rng(17)
        rt = UnifiedHybridRuntime(
            [f"x{i}" for i in range(8)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_bidirectional_bridge=True, top_k_operands=8, history_window=80, min_facts_to_study=32
            ),
            stream="test_u_piecewise",
        )
        tail_errs = []
        for t in range(130):
            x = rng.uniform(-2.0, 2.0, size=8)
            mode = "ALPHA" if rng.random() < 0.5 else "BETA"
            obs_sym = {
                "mode": mode,
                "noise_tag": "N1" if rng.random() < 0.5 else "N2",
                "day": str(t % 3),
            }
            y = float(x[1] * x[2] + x[3]) if mode == "ALPHA" else float(x[4] * x[4] - x[5])
            f = rt.predict(x, obs_sym=obs_sym)
            rt.settle(f, y)
            if t >= 100:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)
        active = list(rt.active_hybrid_rules().values())
        self.assertTrue(any(r.sym_key == "mode" for r in active))

    def test_hybrid_runtime_rejects_pure_noise_with_discrete_distractors(self) -> None:
        rng = np.random.default_rng(77)
        rt = UnifiedHybridRuntime(
            [f"x{i}" for i in range(8)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=8, min_facts_to_study=32),
            stream="test_u_noise",
        )
        for t in range(120):
            x = rng.uniform(-2.0, 2.0, size=8)
            obs_sym = {"m": "A" if rng.random() < 0.5 else "B", "k": str(t % 2)}
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x, obs_sym=obs_sym)
            rt.settle(f, y)
        self.assertEqual(len(rt.active_hybrid_rules()), 0)

    def test_confidence_calibrated_symbolic_arbitration(self) -> None:
        """Symbolic rule overrides uncertain baseline, but defers when baseline is more confident."""
        rt = SymbolicSelfGrowingRuntime(
            SymbolicConfig(min_shadow_trials=3, min_precision=0.70, confidence_margin=0.05),
            stream="test_cal_arb",
        )
        # Train a simple rule to become active (~80% conservative precision)
        for i in range(10):
            val = f"V{i}"
            ctx = ("TAG", "KEY")
            recs = (("TAG", "KEY", val),)
            f = rt.predict(ctx, recs, baseline="WRONG", freeze=True)
            rt.settle(f, val)
        self.assertTrue(len(rt.active_rules()) >= 1)

        # Case 1: Baseline has LOW confidence (0.30) -> symbolic rule overrides!
        f_low = rt.predict(("TAG", "KEY"), (("TAG", "KEY", "NEW_V"),), baseline="BASE", baseline_confidence=0.30, freeze=False)
        self.assertEqual(f_low.formal_pred, "NEW_V")
        self.assertIsNotNone(f_low.chosen_rule_id)

        # Case 2: Baseline has VERY HIGH confidence (0.95) -> symbolic rule defers to baseline!
        f_high = rt.predict(("TAG", "KEY"), (("TAG", "KEY", "NEW_V"),), baseline="BASE", baseline_confidence=0.95, freeze=False)
        self.assertEqual(f_high.formal_pred, "BASE")
        self.assertIsNone(f_high.chosen_rule_id)


if __name__ == "__main__":
    unittest.main()
