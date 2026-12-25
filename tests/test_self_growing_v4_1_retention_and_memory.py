"""Unit tests for v4.1 Capability Retention (LCB, 4-state lifecycle, dormant wakeup) & Episodic Memory."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing.v4 import UnifiedSelfGrowingAgent


class TestV41RetentionAndMemory(unittest.TestCase):
    def test_pure_noise_zero_consolidated_capabilities_and_zero_memory_policies(self) -> None:
        for seed in range(5):
            rng = np.random.default_rng(750 + seed)
            ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(8)], ("y",), seed=seed, stream=f"v41_ut_noise_{seed}")
            for _ in range(120):
                x = rng.normal(0.0, 1.0, size=8)
                ag.settle(ag.predict(x), float(rng.normal(0.0, 1.0)))
            self.assertEqual(len(ag.graph.consolidated_nodes("y")), 0)
            self.assertEqual(len(ag.graph.memory.active_policies("y")), 0)

    def test_m1_rule_plus_discrete_exceptions_cultivates_residual_memory(self) -> None:
        rng = np.random.default_rng(701)
        landmarks = [
            (-1.2, -1.2, +3.6),
            (-1.2, +1.2, -3.4),
            (+1.2, -1.2, +3.8),
            (+1.2, +1.2, -3.5),
            (0.0, 0.0, +4.0),
        ]
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=160, seed=1, stream="v41_ut_m1")
        norm_tail, exc_early, exc_late = [], [], []
        for t in range(280):
            x = rng.uniform(-1.5, 1.5, size=6)
            is_exc = (t % 5 == 4)
            if is_exc:
                k0, k1, delta = landmarks[(t // 5) % len(landmarks)]
                x[0], x[1] = k0, k1
                y = float(x[0] * x[1] + delta)
            else:
                y = float(x[0] * x[1])
            rep = ag.settle(ag.predict(x), y)
            if is_exc:
                if 50 <= t < 110:
                    exc_early.append(rep["formal_errs"]["y"])
                elif t >= 220:
                    exc_late.append(rep["formal_errs"]["y"])
            elif t >= 220:
                norm_tail.append(rep["formal_errs"]["y"])

        self.assertLess(float(np.mean(norm_tail)), 0.05)
        self.assertLess(float(np.mean(exc_late)), 0.25)
        self.assertLess(float(np.mean(exc_late)), float(np.mean(exc_early)) * 0.20)
        act_pols = ag.graph.memory.active_policies("y")
        self.assertTrue(len(act_pols) >= 1)
        self.assertGreater(sum(p.royalty_earned for p in act_pols.values()), 0.0)
        # Only the rare discrete exception landmarks earn positive cross-time F3 credit;
        # normal points never pay back their F2 rent and stay bounded / evaporate!
        paid_cases = [c for c in ag.graph.memory.cases.values() if c.balance > 0.0]
        self.assertGreaterEqual(len(paid_cases), 3)
        self.assertLessEqual(len(paid_cases), 12)
        self.assertLessEqual(len(ag.graph.memory.cases), 48)

    def test_m2_formula_free_oneshot_key_value_memory_cultivation(self) -> None:
        rng = np.random.default_rng(801)
        keys = [
            (-1.5, -1.5), (-1.5, 0.0), (-1.5, 1.5),
            (-0.5, -1.0), (-0.5, 1.0),
            (0.5, -1.0), (0.5, 1.0),
            (1.5, -1.5), (1.5, 0.0), (1.5, 1.5),
        ]
        vals = rng.uniform(-5.0, 5.0, size=len(keys))
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=160, seed=1, stream="v41_ut_m2")
        tail = []
        for t in range(220):
            idx = int(rng.integers(0, len(keys)))
            x = rng.uniform(-1.5, 1.5, size=6)
            x[0], x[1] = keys[idx]
            rep = ag.settle(ag.predict(x), float(vals[idx]))
            if t >= 170:
                tail.append(rep["formal_errs"]["y"])

        self.assertLess(float(np.mean(tail)), 0.15)
        act_pols = ag.graph.memory.active_policies("y")
        self.assertTrue(len(act_pols) >= 1)
        self.assertGreater(sum(p.net_roi for p in act_pols.values()), 0.0)

    def test_m3_continual_dormant_hibernation_and_fast_wakeup(self) -> None:
        rng = np.random.default_rng(901)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=128, seed=1, stream="v41_ut_m3")

        # Phase 1: Law A consolidates
        solve_t1 = 90
        for t in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if solve_t1 == 90 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                solve_t1 = t + 1
        cons_a = set(ag.graph.consolidated_nodes("y").keys())
        self.assertTrue(len(cons_a) >= 1)

        # Phase 2: Pure noise -> Law A hibernates, 0 new consolidated nodes
        for _ in range(70):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(rng.normal(0.0, 1.5)))
        self.assertEqual(len(set(ag.graph.consolidated_nodes("y").keys()) - cons_a), 0)

        # Phase 3: Law B
        for _ in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(x[2] ** 2 - x[3]))
        self.assertTrue(len(ag.graph.dormant_nodes("y")) >= 1)

        # Phase 4: Return to Law A -> fast wakeup from dormant!
        woke = False
        rec_t4 = 60
        tail4 = []
        for t in range(60):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if rep["woken"]:
                woke = True
            if rec_t4 == 60 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                rec_t4 = t + 1
            if t >= 30:
                tail4.append(rep["formal_errs"]["y"])

        self.assertTrue(woke)
        self.assertLess(rec_t4, solve_t1)
        self.assertLess(float(np.mean(tail4)), 0.05)


if __name__ == "__main__":
    unittest.main()
