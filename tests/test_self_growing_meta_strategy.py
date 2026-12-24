"""Unit tests for v3.6 MetaStrategyRuntime (Self-Optimizing Meta-Instructions & RuntimeRoutine Folding)."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    META_BIDIR_SPLICE,
    META_SALIENT_SLICE,
    MetaKnowledgeBank,
    MetaStrategyConfig,
    MetaStrategyRuntime,
)


class TestSelfGrowingMetaStrategy(unittest.TestCase):
    def test_learns_salient_slice_routine_and_transfers_zero_shot_to_unseen_task(self) -> None:
        """Purely from empirical cost + Royalty Credit (ZERO hardcoded routing), learns that
        non-negative non-injective tasks are cheaply solved by META_SALIENT_SLICE, folds a
        RuntimeRoutine, and reuses it on a brand-new unseen task with drastically fewer trials!
        """
        bank = MetaKnowledgeBank(min_ctx_trials=1)

        # Train on 3 distinct non-injective tasks (different variables!) to explore, confirm & fold a routine
        for task_i, (a, b, c) in enumerate(((1, 2, 3), (4, 5, 6), (0, 3, 8))):
            rng = np.random.default_rng(100 + task_i)
            rt = MetaStrategyRuntime(
                [f"x{i}" for i in range(10)],
                kernel_config=KernelConfig(min_shadow_trials=4),
                growth_config=GrowthConfig(top_k_operands=10, history_window=60, min_facts_to_study=24),
                meta_config=MetaStrategyConfig(routine_fold_min_wins=2, routine_fold_min_royalty=8.0),
                meta_bank=bank,
                stream=f"meta_train_{task_i}",
            )
            for _ in range(95):
                x = rng.uniform(-2.0, 2.0, size=10)
                y = float((x[a] * x[b] + x[c]) ** 2)
                f = rt.predict(x)
                rt.settle(f, y)

        # Verify a RuntimeRoutine was folded for non-negative problem shape!
        self.assertTrue(len(bank.routines) >= 1)
        folded_instrs = {r.steps[0][0] for r in bank.routines.values()}
        self.assertIn(META_SALIENT_SLICE, folded_instrs)

        # Brand-new UNSEEN task with fresh variables (7, 8, 9): routine fires immediately!
        rng_test = np.random.default_rng(999)
        rt_test = MetaStrategyRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(min_shadow_trials=4),
            growth_config=GrowthConfig(top_k_operands=10, history_window=60, min_facts_to_study=24),
            meta_bank=bank,
            stream="meta_test_unseen",
        )
        tail_errs = []
        for t in range(85):
            x = rng_test.uniform(-2.0, 2.0, size=10)
            y = float((x[7] * x[8] + x[9]) ** 2)
            f = rt_test.predict(x)
            rt_test.settle(f, y)
            if t >= 60:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)
        self.assertGreaterEqual(rt_test.routine_hits, 1)
        self.assertLess(rt_test.total_search_trials, 40)

    def test_meta_strategy_stops_cleanly_on_pure_noise(self) -> None:
        rng = np.random.default_rng(55)
        rt = MetaStrategyRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(min_shadow_trials=4),
            growth_config=GrowthConfig(top_k_operands=10, history_window=60),
            stream="meta_noise",
        )
        for _ in range(130):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(rng.normal(0.0, 2.0))
            f = rt.predict(x)
            rt.settle(f, y)
        active = [be for be in rt.store.bound_exprs.values() if be.status == "active"]
        self.assertEqual(len(active), 0)
        self.assertGreater(rt.processor.dispatch_counts.get("NOOP_STOP", 0), 90)


if __name__ == "__main__":
    unittest.main()
