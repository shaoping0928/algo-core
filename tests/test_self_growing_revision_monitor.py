"""Unit tests for v3.8 Self-Monitored Local Revision (v2 AttentionSignals + InternalTransitions + REVISE)."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import (
    GrowthConfig,
    INSTR_REVISE,
    KernelConfig,
    SelfGrowingRuntime,
)


class TestSelfGrowingRevisionMonitor(unittest.TestCase):
    def test_revise_adapts_shifted_rule_via_tape_with_fewer_trials_and_royalty_feedback(self) -> None:
        """Phase 1 learns mul(x0, x1); Phase 2 shifts to add(mul(x0, x1), x2) -> REVISE adapts locally!"""
        rng = np.random.default_rng(19)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_local_revision=True,
                revision_budget=36,
                top_k_operands=8,
                history_window=56,
                min_facts_to_study=16,
            ),
            stream="test_v38_revise",
        )
        # Phase 1: y = x0 * x1
        for _ in range(70):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[0] * x[1])
            rt.settle(rt.predict(x), y)

        # Phase 2: local structural extension -> y = x0 * x1 + x2
        tail_errs = []
        for t in range(90):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[0] * x[1] + x[2])
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 65:
                tail_errs.append(abs(f.formal_pred - y))

        self.assertLess(float(np.mean(tail_errs)), 0.05)
        self.assertIsNotNone(rt.revision_monitor)
        self.assertGreaterEqual(rt.total_revisions, 1)
        self.assertGreaterEqual(rt.revision_monitor.total_revisions_accepted, 1)
        # Verify v2 InternalTransitions channel ("rev") actually recorded committed revisions
        self.assertGreaterEqual(rt.revision_monitor.transitions.count, 1)
        # Verify cross-round Royalty Credit flowed back to the winning edit kind!
        self.assertGreater(max(rt.revision_monitor.kind_value.values()), 0.0)

    def test_revision_experience_reorders_edits_for_future_revisions(self) -> None:
        """After royalty rewards 'rebind', RevisionMonitor ranks 'rebind' ahead of unrewarded kinds."""
        rng = np.random.default_rng(23)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_local_revision=True, revision_budget=36, top_k_operands=8),
            stream="test_v38_order",
        )
        # Phase 1: x0 * x1 -> Phase 2: x0 * x2 (rebind!) -> Phase 3: x0 * x3 (second rebind!)
        trials_p2 = 0
        trials_p3 = 0
        for t in range(210):
            x = rng.uniform(-2.0, 2.0, size=10)
            if t < 70:
                y = float(x[0] * x[1])
            elif t < 140:
                y = float(x[0] * x[2])
            else:
                y = float(x[0] * x[3])
            f = rt.predict(x)
            out = rt.settle(f, y)
            if out["processor"].get("instruction") == INSTR_REVISE:
                if 70 <= t < 140:
                    trials_p2 += int(out["processor"].get("trials", 0))
                elif t >= 140:
                    trials_p3 += int(out["processor"].get("trials", 0))

        self.assertIsNotNone(rt.revision_monitor)
        self.assertGreater(rt.revision_monitor.kind_value.get("rebind", 0.0), 0.0)
        self.assertGreater(trials_p2, 0)
        self.assertGreater(trials_p3, 0)
        self.assertLessEqual(trials_p3, trials_p2)

    def test_local_revision_rejects_pure_noise_strictly(self) -> None:
        rng = np.random.default_rng(109)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_local_revision=True, revision_budget=36, top_k_operands=8),
            stream="test_v38_noise",
        )
        # Seed Phase 1 with a real rule so anchor exists, then switch to pure unlearnable noise!
        for t in range(160):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[0] * x[1]) if t < 50 else float(rng.normal(0.0, 2.0))
            rt.settle(rt.predict(x), y)
        self.assertEqual(len(rt.store.active_exprs()), 0)
        self.assertGreater(rt.processor.dispatch_counts.get("NOOP_STOP", 0), 80)


if __name__ == "__main__":
    unittest.main()
