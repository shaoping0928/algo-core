"""Unit tests for v3.11: Vectorized Rollout Exact Parity to Tape Preview & Parsimony Penalty."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import (
    BoundExpression,
    ControlConfig,
    ExprNode,
    GrowthConfig,
    KernelConfig,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
    UnifiedNodeStore,
)


class TestSelfGrowingControlV311(unittest.TestCase):
    def test_vectorized_batch_hazard_matches_tape_preview_exactly(self) -> None:
        """Vectorized batch hazard evaluation must have exact numerical parity with Tape RuleExecutor.preview."""
        rng = np.random.default_rng(13)
        agent = SelfGrowingControlAgent(obs_dim=4, action_space=(0, 1), config=ControlConfig(seed=13))
        for _ in range(45):
            obs = rng.uniform(-2.0, 2.0, size=4)
            agent._update_scale(obs)
            zn = agent._norm_obs(obs)
            y = float(zn[0] ** 2 + abs(zn[2]))
            agent.risk_engine.settle(agent.risk_engine.predict(zn), y)

        fast_be = agent._select_active_fast_expr()
        self.assertIsNotNone(fast_be)
        obs_batch = rng.uniform(-2.0, 2.0, size=(32, 4))
        obs_std = np.sqrt(np.maximum(agent._obs_m2 / max(agent._obs_count, 1), 1e-4))
        batch_vals = agent._eval_hazards_batch(obs_batch, obs_std, fast_be)
        scalar_vals = np.asarray([agent._eval_hazard(obs_batch[i]) for i in range(32)], dtype=np.float64)
        np.testing.assert_allclose(batch_vals, scalar_vals, rtol=1e-10, atol=1e-10)

    def test_parsimony_penalty_prefers_compact_true_law_under_noise(self) -> None:
        """With mild parsimony_penalty, noisy y = sq(x0) + eps selects compact sq(x0) over bloated ASTs."""
        rng = np.random.default_rng(42)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=4),
            growth_config=GrowthConfig(parsimony_penalty=0.01, top_k_operands=6, history_window=56),
            stream="test_v311_parsimony",
        )
        for _ in range(85):
            x = rng.uniform(-2.0, 2.0, size=6)
            y = float(x[0] * x[0] + rng.normal(0.0, 0.08))
            rt.settle(rt.predict(x), y)
        active = list(rt.store.active_exprs().values())
        self.assertTrue(len(active) >= 1)
        self.assertEqual(active[0].expr.format(), "sq(x0)")

    def test_enforce_expr_capacity_deduplicates_active_calibrations(self) -> None:
        """Different calibrations of the same canonical tree must not occupy multiple active slots."""
        store = UnifiedNodeStore(("x0", "x1"), max_active_exprs=3)
        from core.arch.provenance import FactRef

        x0, x1 = ExprNode("var", "x0"), ExprNode("var", "x1")
        same_tree = ExprNode("call", "sub", (x0, x1))
        other_tree = ExprNode("call", "sq", (x0,))
        e1 = BoundExpression("E1", same_tree, FactRef("t", 1).op("s", 0), scale=1.0, status="active", recent_err_ema=0.20)
        e2 = BoundExpression("E2", same_tree, FactRef("t", 2).op("s", 0), scale=1.5, status="active", recent_err_ema=0.12)
        e3 = BoundExpression("E3", other_tree, FactRef("t", 3).op("s", 0), scale=1.0, status="active", recent_err_ema=0.15)
        for be in (e1, e2, e3):
            store.register_bound_expr(be)

        demoted = store.enforce_expr_capacity(exclude={"E2"})
        self.assertEqual(demoted, ["E1"])
        self.assertEqual(set(store.active_exprs()), {"E2", "E3"})

    def test_control_risk_engine_excludes_vm_internal_operands(self) -> None:
        """Control hazard discovery operates over physical rollout space and must not bind vm.* variables."""
        agent = SelfGrowingControlAgent(obs_dim=4, action_space=(0, 1))
        self.assertFalse(agent.risk_engine.gcfg.enable_internal_operands)

    def test_closed_loop_champion_survives_prevention_paradox_demotion(self) -> None:
        """Greedy deployment selects the highest Empirical-Bayes closed-loop utility verified rule even if archived."""
        from core.arch.provenance import FactRef

        agent = SelfGrowingControlAgent(obs_dim=4, action_space=(0, 1))
        e_good = BoundExpression(
            "E_GOOD",
            ExprNode("call", "sq", (ExprNode("var", "x0"),)),
            FactRef("c", 1).op("s", 0),
            status="archived",
            shadow_verified=True,
        )
        e_weak = BoundExpression(
            "E_WEAK",
            ExprNode("var", "x1"),
            FactRef("c", 2).op("s", 0),
            status="active",
            shadow_verified=True,
        )
        agent.risk_engine.store.register_bound_expr(e_good)
        agent.risk_engine.store.register_bound_expr(e_weak)
        agent._baseline_ep_count = 4
        agent._baseline_ep_net_sum = 92.0  # 4 eps x 25 steps, net=23 each (rate=0.92)
        agent._baseline_ep_steps_sum = 100.0
        agent._rule_ep_count = {"E_GOOD": 4, "E_WEAK": 4}
        # E_GOOD: 3x230 + 1x12 unlucky explore crash (702 steps, net=694 -> rate 0.9886)
        # E_WEAK: 4x72 (288 steps, net=280 -> rate 0.9722)
        agent._rule_ep_net_sum = {"E_GOOD": 694.0, "E_WEAK": 280.0}
        agent._rule_ep_steps_sum = {"E_GOOD": 702.0, "E_WEAK": 288.0}

        # During greedy deployment (explore=False), proven champion beats weak active rule
        self.assertEqual(agent._select_active_fast_expr(explore=False).expr_id, "E_GOOD")
        self.assertEqual(agent.best_hazard_expr(), "sq(x0)")
        # During training (explore=True), active pool remains free to explore
        self.assertEqual(agent._select_active_fast_expr(explore=True).expr_id, "E_WEAK")


if __name__ == "__main__":
    unittest.main()
