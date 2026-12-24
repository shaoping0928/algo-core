"""Unit tests for v3.3 capability primitives (Progressive Refinement, Bidirectional Crack-Meeting, Discrete Bridge)."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing.bridge import (
    BidirectionalFrontierBridge,
    SymbolicBidirectionalBridge,
)
from core.self_growing.kernel import KernelConfig
from core.self_growing.runtime import GrowthConfig, SelfGrowingRuntime
from core.self_growing.symbolic import SymbolicPointerRule


class TestSelfGrowingBridge(unittest.TestCase):
    def test_bidirectional_crack_meeting_solves_depth_4_single_task(self) -> None:
        """Scenario 2: y = (x2 * x5) + (x7 * x9) solved via Forward ∩ Backward collision in 1 pass."""
        rng = np.random.default_rng(7)
        n = 60
        mat = {f"x{i}": rng.uniform(-2.0, 2.0, size=n) for i in range(12)}
        y = (mat["x2"] * mat["x5"]) + (mat["x7"] * mat["x9"])
        mat_tr = {k: v[:45] for k, v in mat.items()}
        mat_va = {k: v[45:] for k, v in mat.items()}
        y_tr, y_va = y[:45], y[45:]
        base_va = np.zeros_like(y_va)

        bridge = BidirectionalFrontierBridge()
        res = bridge.solve(
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            base_va,
            top_names=[f"x{i}" for i in range(10)],
            budget_trials=80,
        )
        self.assertIsNotNone(res.best_expr)
        self.assertLess(res.best_val_mae, 1e-4)
        self.assertEqual(res.mode, "bidirectional_splice")
        self.assertGreater(res.spliced_hypotheses, 0)

    def test_progressive_refinement_solves_3_term_composite_step_by_step(self) -> None:
        """Scenario 1: y = (x0 * x1) + (x2 * x3) + sq(x4) solved progressively via local self-acceptance."""
        rng = np.random.default_rng(13)
        n = 72
        mat = {f"x{i}": rng.uniform(-2.0, 2.0, size=n) for i in range(8)}
        y = (mat["x0"] * mat["x1"]) + (mat["x2"] * mat["x3"]) + (mat["x4"] ** 2)
        mat_tr = {k: v[:54] for k, v in mat.items()}
        mat_va = {k: v[54:] for k, v in mat.items()}
        y_tr, y_va = y[:54], y[54:]
        base_va = np.zeros_like(y_va)

        bridge = BidirectionalFrontierBridge(max_refinement_rounds=3)
        res = bridge.solve(
            mat_tr,
            y_tr,
            mat_va,
            y_va,
            base_va,
            top_names=[f"x{i}" for i in range(8)],
            budget_trials=120,
        )
        self.assertIsNotNone(res.best_expr)
        self.assertLess(res.best_val_mae, 1e-4)
        self.assertGreaterEqual(len(res.refinement_steps), 1)

    def test_bridge_rejects_pure_noise_strictly(self) -> None:
        """Safety check: pure noise must produce zero false local acceptances or promotions."""
        rng = np.random.default_rng(99)
        n = 64
        mat = {f"x{i}": rng.uniform(-2.0, 2.0, size=n) for i in range(8)}
        y = rng.normal(0.0, 2.0, size=n)
        mat_tr = {k: v[:48] for k, v in mat.items()}
        mat_va = {k: v[48:] for k, v in mat.items()}
        y_tr, y_va = y[:48], y[48:]
        base_va = np.zeros_like(y_va)

        bridge = BidirectionalFrontierBridge()
        res = bridge.solve(
            mat_tr, y_tr, mat_va, y_va, base_va, top_names=[f"x{i}" for i in range(8)], budget_trials=80
        )
        self.assertEqual(len(res.refinement_steps), 0)

    def test_symbolic_coarse_rule_refinement_and_bidirectional_transitions(self) -> None:
        """Discrete Scenario 1 (coarse -> fine via Hit vs Miss) + Scenario 2 (bidirectional state transitions)."""
        # 1. Coarse rule ptr(q=-1, off=+1) fires on both ("A","K","V1") and ("B","K","V2") -> 50% prec!
        coarse = SymbolicPointerRule(query_offset=-1, memory_offset=1, guards=())
        frames = []
        for i in range(12):
            # Hit when q-2 == "TAG_GOOD" matches record ("TAG_GOOD", "KEY", val);
            # Miss when q-2 == "TAG_BAD" matches record ("TAG_BAD", "KEY", bad) -> coarse fires bad != val!
            val = f"V{i}"
            bad = f"WRONG{i}"
            rec_good = ("TAG_GOOD", "KEY", val)
            rec_bad = ("TAG_BAD", "KEY", bad)
            frames.append((("TAG_GOOD", "KEY"), (rec_good,), val))
            frames.append((("TAG_GOOD", "KEY"), (rec_bad,), val))

        refined = SymbolicBidirectionalBridge.refine_coarse_rule(coarse, frames)
        self.assertTrue(len(refined) >= 1)
        best = refined[0]
        self.assertIn((-2, -1), best.guards)

        # 2. Bidirectional transition search expands far fewer nodes than unidirectional BFS on branching graph
        transitions = []
        # Branching tree of depth 3 from S0 (branching 4 -> 85 nodes), meeting a chain to GOAL of depth 3
        # Build a symmetric double-funnel: S0 -> layer1 (4) -> layer2 (16) -> MID -> layer4 (16) -> layer5 (4) -> GOAL
        for a in range(4):
            transitions.append(("S0", f"f1_{a}", f"L1_{a}"))
            for b in range(4):
                transitions.append((f"L1_{a}", f"f2_{b}", f"L2_{a}_{b}"))
                for c in range(4):
                    transitions.append((f"L2_{a}_{b}", f"f3_{c}", f"L3_{a}_{b}_{c}"))
        # Connect one specific bridge node L3_2_3_1 to GOAL through 2 hops, plus distractors
        transitions.append(("L3_2_3_1", "bridge", "R2_0"))
        transitions.append(("R2_0", "step_g", "GOAL"))
        # Add reverse distractors entering GOAL
        for d in range(6):
            transitions.append((f"D1_{d}", "dist", "GOAL"))
            for e in range(4):
                transitions.append((f"D2_{d}_{e}", "dist", f"D1_{d}"))

        uni = SymbolicBidirectionalBridge.search_unidirectional(transitions, "S0", "GOAL", max_expansions=500)
        bi = SymbolicBidirectionalBridge.search_bidirectional(transitions, "S0", "GOAL", max_expansions=500)
        self.assertTrue(uni.found)
        self.assertTrue(bi.found)
        self.assertEqual(bi.path_states[0], "S0")
        self.assertEqual(bi.path_states[-1], "GOAL")
        self.assertLess(bi.nodes_expanded, uni.nodes_expanded)

    def test_runtime_end_to_end_with_bidirectional_bridge_enabled(self) -> None:
        """Full SelfGrowingRuntime online loop solves y = (x1*x2) + (x3*x4) without any warm-up task."""
        rng = np.random.default_rng(21)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(8)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=8),
            stream="test_v3_3",
        )
        tail_errs = []
        for t in range(85):
            x = rng.uniform(-2.0, 2.0, size=8)
            y = float(x[1] * x[2] + x[3] * x[4])
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 65:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)


if __name__ == "__main__":
    unittest.main()
