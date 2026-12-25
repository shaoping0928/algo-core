"""Unit tests for v3.12 Continuous Conditional Gating / Piecewise Rule Growth."""
from __future__ import annotations

import unittest
import numpy as np

from core.arch.provenance import FactRef
from core.self_growing import (
    BoundExpression,
    ControlConfig,
    ExprNode,
    GrowthConfig,
    KernelConfig,
    RuleProgram,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
)


class TestSelfGrowingConditionalGating(unittest.TestCase):
    def test_symmetric_continuous_piecewise_switch_discovered_and_compiled_to_tape(self) -> None:
        """Discovers y = sq(x1) if x0 < 0 else sq(x2) (identical mean/var on both sides!) in 8D."""
        rng = np.random.default_rng(7)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(8)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig(
                enable_conditional_gating=True,
                enable_bidirectional_bridge=True,
                top_k_operands=6,
                history_window=64,
            ),
            stream="test_v312_sym_piecewise",
        )
        tail_errs = []
        for t in range(110):
            x = rng.uniform(-2.0, 2.0, size=8)
            y = float(x[1] ** 2 if x[0] < 0.0 else x[2] ** 2)
            rec = rt.predict(x)
            rep = rt.settle(rec, y)
            if t >= 80:
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 0.05)
        active = list(rt.store.active_exprs().values())
        self.assertTrue(any("select(lt(x0" in be.expr.format() for be in active))
        # Verify native Tape compilation matches eval_dict exactly
        gated = next(be for be in active if "select(lt(x0" in be.expr.format())
        prog = RuleProgram.compile(gated.expr, lifted_ops=rt.store.op_pool.operators, scale=gated.scale, bias=gated.bias)
        probe = {f"x{i}": float(v) for i, v in enumerate(rng.uniform(-2.0, 2.0, size=8))}
        run = prog.run(probe, trace=False)
        self.assertEqual(run.status, "end")
        expected = gated.scale * gated.expr.eval_dict(probe, atomic_ops=rt.atomics, lifted_ops=rt.store.op_pool.operators) + gated.bias
        self.assertAlmostEqual(run.image.cells[prog.output], expected, places=10)

    def test_deadzone_one_sided_piecewise_rule_discovery(self) -> None:
        """Discovers one-sided dead-zone law y = 0 if x0 < 0 else abs(x1) in 6D."""
        rng = np.random.default_rng(19)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig(enable_conditional_gating=True, history_window=64),
            stream="test_v312_deadzone",
        )
        tail_errs = []
        for t in range(100):
            x = rng.uniform(-2.0, 2.0, size=6)
            y = 0.0 if x[0] < 0.0 else float(abs(x[1]))
            rec = rt.predict(x)
            rep = rt.settle(rec, y)
            if t >= 75:
                tail_errs.append(rep["formal_err"])
        self.assertLess(float(np.mean(tail_errs)), 0.05)
        self.assertTrue(any("select(lt(x0" in be.expr.format() for be in rt.store.active_exprs().values()))

    def test_nonzero_arbitrary_threshold_piecewise_recovery(self) -> None:
        """1D exact threshold refinement discovers non-zero boundary y = sq(x1) if x0 < 0.65 else abs(x2)."""
        rng = np.random.default_rng(53)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig(enable_conditional_gating=True, history_window=72),
            stream="test_v312_nonzero_tau",
        )
        tail_errs = []
        for t in range(130):
            x = rng.uniform(-2.0, 2.0, size=6)
            y = float(x[1] ** 2 if x[0] < 0.65 else abs(x[2]))
            rec = rt.predict(x)
            rep = rt.settle(rec, y)
            if t >= 95:
                tail_errs.append(rep["formal_err"])
        self.assertLess(float(np.mean(tail_errs)), 0.08)
        self.assertTrue(any("select(lt(x0" in be.expr.format() for be in rt.store.active_exprs().values()))

    def test_context_only_gate_variable_isolated_from_drive_leaves_and_v2_baseline(self) -> None:
        """Read-only context_names can gate branches (lt(c0, 0)) without leaking into algebraic leaves or v2_predictor."""
        rng = np.random.default_rng(31)
        rt = SelfGrowingRuntime(
            ["x0", "x1", "x2"],
            context_names=("c0",),
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig(enable_conditional_gating=True, history_window=64),
            stream="test_v312_ctx_gate",
        )
        tail_errs = []
        for t in range(110):
            x = rng.uniform(-2.0, 2.0, size=3)
            c0 = float(rng.uniform(-2.0, 2.0))
            y = float(x[0] ** 2 if c0 < 0.0 else abs(x[1]))
            rec = rt.predict(x, context={"c0": c0})
            rep = rt.settle(rec, y)
            if t >= 80:
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 0.05)
        gated = [be for be in rt.store.active_exprs().values() if "select(lt(c0" in be.expr.format()]
        self.assertTrue(len(gated) >= 1)
        # Verify c0 is ONLY inside the lt() guard, never inside the two algebraic branches!
        expr = gated[0].expr
        self.assertNotIn("c0", expr.args[1].referenced_vars())
        self.assertNotIn("c0", expr.args[2].referenced_vars())

    def test_conditional_gating_zero_false_promotions_on_pure_noise(self) -> None:
        """Enabling conditional gating must never falsely promote splits on pure Gaussian noise."""
        rng = np.random.default_rng(101)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(8)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=56),
            stream="test_v312_noise_safe",
        )
        for _ in range(120):
            x = rng.normal(0.0, 1.0, size=8)
            y = float(rng.normal(0.0, 1.0))
            rt.settle(rt.predict(x), y)
        self.assertEqual(len(rt.store.active_exprs()), 0)

    def test_control_batch_rollout_exact_parity_on_context_gated_hazard_expr(self) -> None:
        """Control vectorized batch hazard matches Tape preview to 1e-10 for context-gated select(lt(c2, 0), sq(x3), sq(x0))."""
        rng = np.random.default_rng(42)
        agent = SelfGrowingControlAgent(obs_dim=4, action_space=(0, 1), config=ControlConfig(seed=42))
        agent._ctrl_mask = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float64)
        for _ in range(10):
            agent._update_scale(rng.uniform(-2.0, 2.0, size=4))

        gated_expr = ExprNode(
            "call",
            "select",
            (
                ExprNode("call", "lt", (ExprNode("var", "c2"), ExprNode("const", 0.0))),
                ExprNode("call", "sq", (ExprNode("var", "x3"),)),
                ExprNode("call", "sq", (ExprNode("var", "x0"),)),
            ),
        )
        be = BoundExpression(
            "E_GATED",
            gated_expr,
            FactRef("ctrl", 1).op("study", 0),
            status="active",
            shadow_verified=True,
            scale=0.75,
            bias=0.1,
        )
        agent.risk_engine.executor.prepare(be)
        agent.risk_engine.store.register_bound_expr(be)

        fast_be = agent._select_active_fast_expr(explore=True)
        self.assertIsNotNone(fast_be)
        self.assertEqual(fast_be.expr_id, "E_GATED")

        obs_batch = rng.uniform(-2.0, 2.0, size=(32, 4))
        obs_std = np.sqrt(np.maximum(agent._obs_m2 / max(agent._obs_count, 1), 1e-4))
        batch_vals = agent._eval_hazards_batch(obs_batch, obs_std, fast_be)
        scalar_vals = np.asarray([agent._eval_hazard(obs_batch[i]) for i in range(32)], dtype=np.float64)
        np.testing.assert_allclose(batch_vals, scalar_vals, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
