"""Unit tests for v3.13 Hidden-State Diagnostic Routing & Online Stateful RuleProgram Growth."""
from __future__ import annotations

from math import fsum
import unittest
import numpy as np

from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    RuleProgram,
    SelfGrowingRuntime,
    diagnose_hidden_state,
)


class TestSelfGrowingStatefulGrowth(unittest.TestCase):
    def assert_ledger_cost(self, rt: SelfGrowingRuntime) -> None:
        ledger_sum = fsum(r.cost for r in rt.kernel.ledger.records.values())
        self.assertAlmostEqual(rt.kernel.total_cost_spent, ledger_sum, places=9)

    def test_online_additive_accumulator_growth_and_exact_ledger_cost(self) -> None:
        """SelfGrowingRuntime autonomously grows native stateful Tape accumulator y_t = y_{t-1} + x1 in 6D."""
        rng = np.random.default_rng(13)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_accum",
        )
        y = 2.0
        tail_errs = []
        for t in range(85):
            x = rng.uniform(-1.5, 1.5, size=6)
            y = float(y + x[1])
            rep = rt.settle(rt.predict(x), y)
            if t >= 50:
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 1e-9)
        active = list(rt.store.active_exprs().values())
        self.assertTrue(any(isinstance(be.expr, RuleProgram) for be in active))
        self.assert_ledger_cost(rt)

    def test_online_hidden_bias_drift_tracker_over_nonlinear_drive(self) -> None:
        """Autonomously grows stateful bias tracker for y_t = x0 * x1 + hidden_bias_t (jumping every 20 steps)."""
        rng = np.random.default_rng(29)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(5)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_bias_drift",
        )
        bias = 3.0
        tail_errs = []
        for t in range(100):
            if t > 0 and t % 20 == 0:
                bias = float(bias + rng.choice([-4.0, 5.0]))
            x = rng.uniform(-1.5, 1.5, size=5)
            y = float(x[0] * x[1] + bias)
            rep = rt.settle(rt.predict(x), y)
            # Measure non-jump steps after discovery (1-step resync after each jump is causal minimum!)
            if t >= 55 and (t % 20 != 0):
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 1e-6)
        self.assertTrue(any(isinstance(be.expr, RuleProgram) for be in rt.store.active_exprs().values()))
        self.assert_ledger_cost(rt)

    def test_online_guarded_hidden_scale_tracker_survives_zero_drive(self) -> None:
        """Autonomously grows guarded hidden-scale tracker y_t = k_t * x0 without div-by-zero fault."""
        rng = np.random.default_rng(41)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(4)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_scale_track",
        )
        scale = 2.5
        tail_errs = []
        for t in range(100):
            if t in (35, 70):
                scale = -3.0 if t == 35 else 4.0
            x = rng.uniform(-2.0, 2.0, size=4)
            if t == 80:
                x[0] = 0.0  # exact zero drive must NOT fault guarded div writeback!
            y = float(scale * x[0])
            rep = rt.settle(rt.predict(x), y)
            if t >= 60 and t not in (70,):
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 1e-6)
        self.assertTrue(any(isinstance(be.expr, RuleProgram) for be in rt.store.active_exprs().values()))
        self.assert_ledger_cost(rt)

    def test_online_momentum_ramp_extrapolator(self) -> None:
        """Autonomously grows velocity/ramp program for y_t = s_t + x0 where s_t = s_{t-1} + 0.75."""
        rng = np.random.default_rng(57)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(4)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_momentum",
        )
        s = 1.0
        tail_errs = []
        for t in range(90):
            s += 0.75
            x = rng.uniform(-1.5, 1.5, size=4)
            y = float(s + x[0])
            rep = rt.settle(rt.predict(x), y)
            if t >= 55:
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 1e-6)
        self.assertTrue(any(isinstance(be.expr, RuleProgram) for be in rt.store.active_exprs().values()))

    def test_post_noise_reopen_solves_stateful_accumulator(self) -> None:
        """After pure noise triggers MemoryStudyGate veto/NOOP, entering a stateful accumulator reopens & solves it."""
        rng = np.random.default_rng(73)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_noise_to_stateful",
        )
        # Phase 1: 80 steps pure noise
        for _ in range(80):
            x = rng.normal(0.0, 1.0, size=6)
            rt.settle(rt.predict(x), float(rng.normal(0.0, 1.0)))
        self.assertEqual(len(rt.store.active_exprs()), 0)

        # Phase 2: 90 steps additive accumulator y_t = y_{t-1} + x0
        y = 0.0
        tail_errs = []
        for t in range(90):
            x = rng.uniform(-1.0, 1.0, size=6)
            y = float(y + x[0])
            rep = rt.settle(rt.predict(x), y)
            if t >= 65:
                tail_errs.append(rep["formal_err"])
        self.assertLess(float(np.mean(tail_errs)), 1e-6)

    def test_pure_noise_and_stateless_law_never_trigger_stateful_programs(self) -> None:
        """Hidden-state diagnostic stays silent on pure Gaussian noise and solved stateless laws."""
        rng = np.random.default_rng(99)
        noise = rng.normal(0.0, 1.0, size=64)
        self.assertFalse(diagnose_hidden_state(noise).is_stateful)

        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v313_stateless_clean",
        )
        for _ in range(90):
            x = rng.uniform(-2.0, 2.0, size=6)
            rt.settle(rt.predict(x), float(x[0] * x[1]))
        self.assertFalse(any(isinstance(be.expr, RuleProgram) for be in rt.store.bound_exprs.values()))


if __name__ == "__main__":
    unittest.main()
