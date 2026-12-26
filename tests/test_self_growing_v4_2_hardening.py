"""Unit tests for v4.2 hardening: compound-drive Tape feedback, wakeup, case->rule, real control."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import connect_world
from core.legacy.env.cartpole_env import DelayedCartPole
from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    GraphNode,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)


class TestV42Hardening(unittest.TestCase):
    def test_compound_drive_bias_tracker_feedback_is_exact(self) -> None:
        """y = x0*x1 + bias_t (bias jumps every 25 steps): feedback must recompute mul(x0,x1)."""
        for seed in (0, 1):
            rng = np.random.default_rng(420 + seed)
            ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(5)], ("y",), seed=seed, stream=f"v42_ut_s2_{seed}")
            bias, tail = 1.0, []
            for t in range(160):
                if t > 0 and t % 25 == 0:
                    bias = float(rng.uniform(-4.0, 4.0))
                x = rng.uniform(-1.5, 1.5, size=5)
                rep = ag.settle(ag.predict(x), float(x[0] * x[1] + bias))
                if t >= 120 and (t % 25 != 0):
                    tail.append(rep["formal_errs"]["y"])
            self.assertLess(float(np.mean(tail)), 0.05)

    def test_dormant_wakeup_recovers_returning_law_faster_than_cold_start(self) -> None:
        rng = np.random.default_rng(901)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), max_history=128, seed=1, stream="v42_ut_m3")
        solve_t1 = 90
        for t in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if solve_t1 == 90 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                solve_t1 = t + 1
        for _ in range(70):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(rng.normal(0.0, 1.5)))
        for _ in range(90):
            x = rng.uniform(-1.5, 1.5, size=6)
            ag.settle(ag.predict(x), float(x[2] ** 2 - x[3]))
        rec_t4, tail = 60, []
        for t in range(60):
            x = rng.uniform(-1.5, 1.5, size=6)
            rep = ag.settle(ag.predict(x), float(x[0] * x[1]))
            if rec_t4 == 60 and rep["formal_errs"]["y"] < 0.05 and ag.graph.active_nodes("y"):
                rec_t4 = t + 1
            if t >= 30:
                tail.append(rep["formal_errs"]["y"])
        self.assertLess(rec_t4, solve_t1)
        self.assertLess(float(np.mean(tail)), 0.05)

    def test_case_to_rule_both_phases_exact_and_rule_grown(self) -> None:
        """Discrete repeats (memory-friendly) then continuous stream: error stays ~0 throughout."""
        rng = np.random.default_rng(1000)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), max_history=140, seed=0, stream="v42_ut_h2")
        pts = np.linspace(-1.4, 1.4, 10)
        p1_tail, p2_tail = [], []
        for t in range(120):
            x = rng.uniform(-1.5, 1.5, size=4)
            x[0] = float(pts[int(rng.integers(0, len(pts)))])
            rep = ag.settle(ag.predict(x), float(2.0 * x[0] ** 2 - 1.0))
            if t >= 90:
                p1_tail.append(rep["formal_errs"]["y"])
        for t in range(160):
            x = rng.uniform(-1.5, 1.5, size=4)
            rep = ag.settle(ag.predict(x), float(2.0 * x[0] ** 2 - 1.0))
            if t >= 120:
                p2_tail.append(rep["formal_errs"]["y"])
        self.assertLess(float(np.mean(p1_tail)), 0.05)
        self.assertLess(float(np.mean(p2_tail)), 0.05)
        self.assertTrue(len(ag.graph.active_nodes("y")) >= 1)

    def test_memory_slots_zero_disables_memory_cleanly(self) -> None:
        rng = np.random.default_rng(5)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), memory_max_slots=0, seed=0, stream="v42_ut_nomem")
        for _ in range(80):
            x = rng.uniform(-1.5, 1.5, size=4)
            ag.settle(ag.predict(x), float(x[0] * x[1]))
        self.assertEqual(len(ag.graph.memory.cases), 0)
        self.assertEqual(len(ag.graph.memory.active_policies("y")), 0)

    def test_delayed_cartpole_lag2_far_above_random_baseline(self) -> None:
        """Real hard control smoke test with ZERO task code (random policy survives ~10-20 steps)."""
        env = connect_world(DelayedCartPole(seed=0, lag=2, cap=500))
        ag = UnifiedControlAgent(
            obs_dim=5,
            action_space=(0, 1),
            config=UnifiedControlConfig(horizon=7, lag=2, max_rollout_seqs=32, cold_start_steps=80, seed=0),
            stream="v42_ut_cp",
        )
        for _ in range(30):
            ag.run_episode(env, max_steps=500, train=True)
        evals = [ag.run_episode(env, max_steps=500, train=False)["steps"] for _ in range(5)]
        self.assertGreater(float(np.mean(evals)), 100.0)
        # Graph-native controllability: external clocks must be identified as uncontrollable
        self.assertLess(float(np.sum(ag._ctrl_mask)), float(len(ag._ctrl_mask)))

    def test_mean_f2_cost_avoids_double_scaling_in_rollout(self) -> None:
        ag = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(rollout_cost_scale=0.0005, seed=0),
            stream="v42_ut_f2",
        )
        prog = RuleProgram.compile(ExprNode("var", "s0"), limit=64)
        origin = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n0")
        nd = GraphNode(
            node_id="n0",
            target_port="dx0",
            program=prog,
            image=prog.tape,
            deps=("s0",),
            edit_kind="compose",
            origin_ref=origin,
            canonical_key="s0",
            expr_tree=ExprNode("var", "s0"),
            status="provisional",
        )
        self.assertAlmostEqual(nd.mean_f2_cost(0.0005), float(max(1, prog.split)) * 0.0005, places=10)
        nd.shadow_trials = 4
        nd.shadow_cost_sum = 0.012
        self.assertAlmostEqual(nd.mean_f2_cost(0.0005), 0.003, places=10)
        nd.live_uses = 5
        nd.live_cost_sum = 0.025
        self.assertAlmostEqual(nd.mean_f2_cost(0.0005), 0.005, places=10)

        self.assertTrue(ag.agent.graph.register_node(nd))
        ag.agent.graph.invalidate_topo()
        dx_chain, _, chosen = ag._select_rollout_nodes()
        self.assertEqual(chosen.get("dx0"), "n0")
        _, batch_cost = ag._step_dynamics_batch(
            np.zeros((8, 3), dtype=np.float64), None, np.zeros(8, dtype=np.float64), dx_chain, chosen
        )
        self.assertAlmostEqual(batch_cost, 8.0 * 0.005, places=10)

    def test_select_rollout_nodes_skips_dangling_dependencies(self) -> None:
        ag = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(rollout_cost_scale=0.0005, seed=0),
            stream="v42_ut_dangling",
        )
        p0 = RuleProgram.compile(ExprNode("var", "s0"), limit=64)
        p1 = RuleProgram.compile(ExprNode("var", "n_missing"), limit=64)
        o0 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n0")
        o1 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n1")
        n0 = GraphNode(
            node_id="n0",
            target_port="dx0",
            program=p0,
            image=p0.tape,
            deps=("s0",),
            edit_kind="compose",
            origin_ref=o0,
            canonical_key="s0",
            expr_tree=ExprNode("var", "s0"),
            status="provisional",
            recent_err_ema=0.05,
            recent_errs=[0.05] * 4,
            live_uses=4,
        )
        n1 = GraphNode(
            node_id="n1",
            target_port="dx0",
            program=p1,
            image=p1.tape,
            deps=("n_missing",),
            edit_kind="compose",
            origin_ref=o1,
            canonical_key="n_missing",
            expr_tree=ExprNode("var", "n_missing"),
            status="provisional",
            recent_err_ema=0.0,
            recent_errs=[0.0] * 4,
            live_uses=4,
        )
        self.assertTrue(ag.agent.graph.register_node(n0))
        self.assertTrue(ag.agent.graph.register_node(n1))
        ag.agent.graph.invalidate_topo()
        dx_chain, _, chosen = ag._select_rollout_nodes()
        self.assertEqual(chosen.get("dx0"), "n0")
        self.assertEqual(dx_chain, ["n0"])

    def test_zombie_node_with_dead_dependency_is_cleaned_by_homeostasis(self) -> None:
        ag = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(rollout_cost_scale=0.0005, seed=0),
            stream="v42_ut_zombie",
        )
        p0 = RuleProgram.compile(ExprNode("var", "s0"), limit=64)
        p1 = RuleProgram.compile(ExprNode("var", "n0"), limit=64)
        o0 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n0")
        o1 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n1")
        n0 = GraphNode(
            node_id="n0",
            target_port="dx0",
            program=p0,
            image=p0.tape,
            deps=("s0",),
            edit_kind="compose",
            origin_ref=o0,
            canonical_key="s0",
            expr_tree=ExprNode("var", "s0"),
            status="provisional",
        )
        n1 = GraphNode(
            node_id="n1",
            target_port="dx1",
            program=p1,
            image=p1.tape,
            deps=("n0",),
            edit_kind="compose",
            origin_ref=o1,
            canonical_key="n0",
            expr_tree=ExprNode("var", "n0"),
            status="provisional",
        )
        self.assertTrue(ag.agent.graph.register_node(n0))
        self.assertTrue(ag.agent.graph.register_node(n1))
        ag.agent.kernel._demote_or_hibernate(n0)
        ag.agent.graph.invalidate_topo()
        removed = ag.agent.kernel._enforce_homeostasis()
        self.assertIn("n1", removed)
        self.assertFalse(n1.is_active)


if __name__ == "__main__":
    unittest.main()
