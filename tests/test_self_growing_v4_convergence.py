"""Unit tests for v4.3 self-referential Tape meta-control & task-level F5 ratchet."""
from __future__ import annotations

import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    INTERNAL_FEATURE_NAMES,
    GraphNode,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
    SelfPlasticityConfig,
    SelfPlasticityController,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
)
from core.self_growing.v4.edits import _balance_tail_training_slice, _split_balanced_sign


class TestSelfMetaConvergence(unittest.TestCase):
    def test_tail_err_prevents_false_convergence_on_rare_catastrophic_errors(self) -> None:
        ag = UnifiedSelfGrowingAgent(["x0"], ("y",), seed=0)
        mon = InternalStateMonitor(ag, "y")
        ag.graph.port_base_err_ema["y"] = 1.0
        ag.graph.port_err_ema["y"] = 0.08  # Routine mean looks low (ratio=0.08 <= 0.15)

        for idx in range(32):
            ferr = 1.5 if idx in (2, 12, 22) else 0.0
            fr = ag.predict(np.array([float(idx)]))
            ag.kernel._pending = None
            mon.record_step(np.array([float(idx)]), fr, {"formal_errs": {"y": ferr}})

        mon._unproductive_streak = 2.0
        for idx in range(32, 36):
            fr = ag.predict(np.array([float(idx)]))
            ag.kernel._pending = None
            mon.record_step(np.array([float(idx)]), fr, {"formal_errs": {"y": 0.0}})

        obs = mon.observe(np.array([0.0]))
        self.assertGreater(obs["int_tail_err"], 0.45)
        self.assertGreater(mon._unproductive_streak, 0.0)
        self.assertFalse(mon.is_converged())

    def test_balance_tail_training_slice_never_touches_holdout_va(self) -> None:
        n_total = 48
        split = int(0.75 * n_total)
        x_all = np.arange(n_total, dtype=np.float64)
        y_all = np.where(np.arange(n_total) % 10 == 0, 5.0, 0.0)
        r_all = y_all.copy()

        mat_tr = {"x0": x_all[:split]}
        mat_va = {"x0": x_all[split:].copy()}
        y_tr, y_va = y_all[:split], y_all[split:].copy()
        r_tr = r_all[:split]

        bal_mat, bal_y, bal_r = _balance_tail_training_slice(mat_tr, y_tr, r_tr)
        self.assertLess(len(bal_y), len(y_tr))
        self.assertGreater(float(np.mean(np.abs(bal_r) > 1.0)), float(np.mean(np.abs(r_tr) > 1.0)))
        self.assertTrue(np.array_equal(mat_va["x0"], x_all[split:]))
        self.assertTrue(np.array_equal(y_va, y_all[split:]))

    def test_self_plasticity_grows_real_tape_meta_node_without_fsm(self) -> None:
        rng = np.random.default_rng(77)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y0", "y1"),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=77),
            seed=77,
        )
        for phase in range(4):
            for _ in range(110):
                x = rng.uniform(-1.0, 1.0, size=6)
                if phase == 0:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                elif phase == 1:
                    y0, y1 = x[2] ** 2 - 0.5 * x[4], abs(x[0] - x[5])
                elif phase == 2:
                    y0, y1 = abs(x[1] + x[3]), x[4] * x[5]
                else:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                ag.settle(ag.predict(x), {"y0": float(y0), "y1": float(y1)})

        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        rules = ctrl.meta.active_meta_rules()
        self.assertGreaterEqual(len(rules), 1, f"Expected real Tape meta-node, got summary={ctrl.summary()}")
        self.assertGreater(ctrl.total_promotions_credited, 0)
        self.assertGreater(ctrl.meta.pos_count, 0)
        self.assertGreater(ctrl.meta.neg_count, 0)

        audit = audit_meta_rules(ctrl.meta)
        self.assertTrue(audit["has_rules"])
        self.assertGreater(audit["voc_novel"], 0.0, f"Expected positive VOC on novel quadrant: {audit}")
        self.assertLess(audit["voc_familiar"], audit["voc_novel"], f"Expected familiar < novel: {audit}")

        conv_obs = {
            "int_err_ratio": 0.02,
            "int_surprise": 0.5,
            "int_disagreement": 0.0,
            "int_novelty": 0.05,
            "int_fail_streak": 0.0,
            "int_has_active": 1.0,
            "int_tail_err": 0.05,
        }
        high_err_obs = {
            "int_err_ratio": 1.2,
            "int_surprise": 1.8,
            "int_disagreement": 0.8,
            "int_novelty": 0.9,
            "int_fail_streak": 0.0,
            "int_has_active": 0.0,
            "int_tail_err": 1.6,
        }
        ctrl.monitors["y0"]._settled_errs = [0.02] * 16
        ag.graph.port_base_err_ema["y0"] = 1.0
        ag.graph.port_err_ema["y0"] = 0.02
        u_conv = ctrl._next_plasticity("y0", conv_obs)

        ctrl.monitors["y0"]._settled_errs = [1.2] * 16
        ag.graph.port_err_ema["y0"] = 1.2
        u_high = ctrl._next_plasticity("y0", high_err_obs)
        self.assertGreater(u_high, u_conv)

    def test_shadow_promotion_across_window_boundary_credits_royalty(self) -> None:
        rng = np.random.default_rng(19)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(4)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=19),
            seed=19,
        )
        for _ in range(90):
            x = rng.uniform(-1.5, 1.5, size=4)
            y = float(x[0] * x[1])
            ag.settle(ag.predict(x), y)

        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        self.assertGreaterEqual(ctrl.total_promotions_credited, 1)
        self.assertGreaterEqual(ctrl.meta.pos_count, 1)
        self.assertGreaterEqual(ctrl.skipped_zero_work_windows, 1)

    def test_zero_aligned_plasticity_idles_on_nonpositive_voc(self) -> None:
        ag = UnifiedSelfGrowingAgent(["x0"], ("y",), enable_self_meta=True, plasticity_config=SelfPlasticityConfig(probe_eps=0.0, seed=5), seed=5)
        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        o_ref = ctrl.meta.meta_agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="meta_voc")
        prog = RuleProgram.compile(ExprNode("var", "int_err_ratio"), limit=64)
        nd = GraphNode(
            node_id="n_test",
            target_port="meta_voc",
            program=prog,
            image=prog.tape,
            deps=("int_err_ratio",),
            edit_kind="compose",
            origin_ref=o_ref,
            canonical_key="test_voc",
            expr_tree=ExprNode("var", "int_err_ratio"),
            scale=1.0,
            bias=0.0,
            status="provisional",
        )
        self.assertTrue(ctrl.meta.meta_agent.graph.register_node(nd))
        ctrl.meta.meta_agent.graph.invalidate_topo()

        def _obs(err: float) -> dict[str, float]:
            return {
                "int_err_ratio": err,
                "int_surprise": 0.5,
                "int_disagreement": 0.1,
                "int_novelty": 0.5,
                "int_fail_streak": 0.0,
                "int_has_active": 1.0,
                "int_tail_err": err,
            }

        self.assertEqual(ctrl._next_plasticity("y", _obs(-0.2)), 0.0)
        self.assertEqual(ctrl._next_plasticity("y", _obs(0.0)), 0.0)
        u_local = ctrl._next_plasticity("y", _obs(0.3))
        self.assertGreaterEqual(u_local, 0.20)
        self.assertLess(u_local, 0.65)
        u_deep = ctrl._next_plasticity("y", _obs(1.5))
        self.assertGreaterEqual(u_deep, 0.65)

    def test_port_scoped_delayed_burst_does_not_cross_contaminate_ports(self) -> None:
        meta = MetaControlAgent(MetaControlConfig(credit_window=4, credit_decay=0.70, cost_weight=0.25, seed=31))
        obs_a = {k: 0.9 for k in INTERNAL_FEATURE_NAMES}
        obs_b = {k: 0.1 for k in INTERNAL_FEATURE_NAMES}
        meta.record_delayed_think(obs_b, edit_cost=0.4, royalty_gain=0.0, is_mastered=False, allow_meta_edits=False, burst_key="port_b")
        meta.record_delayed_think(obs_a, edit_cost=0.4, royalty_gain=4.0, is_mastered=False, allow_meta_edits=False, burst_key="port_a")
        # port_a's promotion must settle ONLY port_a and leave port_b's pending burst intact!
        self.assertEqual(len(meta._pending_bursts["port_a"]), 0)
        self.assertEqual(len(meta._pending_bursts["port_b"]), 1)
        self.assertEqual(len(meta.meta_agent.graph.history), 1)

    def test_task_level_f5_ratchet_demotes_harmful_node_and_wakes_dormant(self) -> None:
        ag = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(enable_self_meta=True, seed=0),
            stream="v43_ratchet_ut",
        )
        p_good = RuleProgram.compile(ExprNode("var", "s0"), limit=64)
        p_bad = RuleProgram.compile(ExprNode("var", "s1"), limit=64)
        o0 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n_old")
        o1 = ag.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="n_bad")
        n_old = GraphNode(
            node_id="n_old",
            target_port="dx0",
            program=p_good,
            image=p_good.tape,
            deps=("s0",),
            edit_kind="compose",
            origin_ref=o0,
            canonical_key="s0",
            expr_tree=ExprNode("var", "s0"),
            status="dormant",
            live_gain_sum=5.0,
            recent_err_ema=0.01,
        )
        n_bad = GraphNode(
            node_id="n_bad",
            target_port="dx0",
            program=p_bad,
            image=p_bad.tape,
            deps=("s1",),
            edit_kind="compose",
            origin_ref=o1,
            canonical_key="s1",
            expr_tree=ExprNode("var", "s1"),
            status="provisional",
            recent_err_ema=0.5,
        )
        self.assertTrue(ag.agent.graph.register_node(n_old))
        self.assertTrue(ag.agent.graph.register_node(n_bad))
        ag.agent.graph.invalidate_topo()

        ag._watched_promotions.append(
            {"nid": "n_bad", "port": "dx0", "pre_util": 0.90, "eps_checked": 0, "ep_utils": []}
        )
        for _ in range(3):
            ag._on_episode_end_ratchet(ep_steps=10, max_steps=100, ep_pain=1.0)  # ep_util = -0.40

        self.assertEqual(n_bad.status, "archived")
        self.assertEqual(n_old.status, "consolidated")
        self.assertEqual(len(ag._ratchet_demotions), 1)
        assert ag.agent.plasticity_ctrl is not None
        self.assertLess(ag.agent.plasticity_ctrl._win_task_bonus["dx0"], 0.0)

    def test_sparse_high_residual_memory_resists_pure_noise_false_promotion(self) -> None:
        false_promos = 0
        for seed in (10, 11, 12):
            rng = np.random.default_rng(seed)
            ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), seed=seed)
            promoted_any = False
            for t in range(90):
                x = rng.uniform(-1.0, 1.0, size=4)
                fr = ag.predict(x)
                ag.settle(fr, float(rng.normal(0.0, 1.0)), allow_edits=False)
                if t >= 35 and (t % 10 == 0):
                    ag.editor.maybe_edit_port("y", sparse_surprise=True)
                if any(pid in ag.graph.memory.active_policies("y") for pid in ag.graph.memory.policies):
                    promoted_any = True
            if promoted_any:
                false_promos += 1
        self.assertLessEqual(false_promos, 1)

    def test_shadow_in_flight_does_not_inflate_fail_streak(self) -> None:
        ag = UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=3, probe_eps=0.0, seed=11),
            seed=11,
        )
        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        mon = ctrl.monitors["y"]
        p_sh = RuleProgram.compile(ExprNode("var", "x0"), limit=64)
        o_sh = ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target="y")
        nd_sh = GraphNode(
            node_id="n_sh",
            target_port="y",
            program=p_sh,
            image=p_sh.tape,
            deps=("x0",),
            edit_kind="compose",
            origin_ref=o_sh,
            canonical_key="x0_sh",
            expr_tree=ExprNode("var", "x0"),
            status="shadow",
        )
        self.assertTrue(ag.graph.register_node(nd_sh))

        ctrl.plasticity["y"] = 0.50
        for step in range(3):
            fr = ag.predict(np.array([float(step), 1.0]))
            ag.kernel._pending = None
            ctrl.on_settle("y", np.array([float(step), 1.0]), fr, {"formal_errs": {"y": 0.5}, "promoted": (), "edit_outcomes": ()})
            if step == 0:
                ag.kernel.charge_cost(0.05, phase="edit", kind="compose", target="y")
        self.assertEqual(mon._unproductive_streak, 0.0)

        ctrl.plasticity["y"] = 0.50
        for step in range(3, 6):
            fr = ag.predict(np.array([float(step), 1.0]))
            ag.kernel._pending = None
            ctrl.on_settle(
                "y",
                np.array([float(step), 1.0]),
                fr,
                {"formal_errs": {"y": 0.5}, "promoted": (), "edit_outcomes": [("compose", "y", -0.02)] if step == 3 else ()},
            )
            if step == 3:
                ag.kernel.charge_cost(0.05, phase="edit", kind="compose", target="y")
        self.assertGreater(mon._unproductive_streak, 0.0)

    def test_confirmed_safety_probe_does_not_flood_meta_history(self) -> None:
        ag = UnifiedSelfGrowingAgent(
            ["x0"],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=3, probe_eps=0.0, seed=13),
            seed=13,
        )
        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        ctrl._win_is_probe["y"] = True
        ctrl.plasticity["y"] = 0.75
        for step in range(3):
            fr = ag.predict(np.array([float(step)]))
            ag.kernel._pending = None
            ctrl.on_settle("y", np.array([float(step)]), fr, {"formal_errs": {"y": 0.5}, "promoted": (), "edit_outcomes": ()})
            if step == 0:
                ag.kernel.charge_cost(0.05, phase="edit", kind="compose", target="y")
        self.assertEqual(ctrl.skipped_confirmed_probes, 1)
        self.assertEqual(ctrl.meta.settled_count, 0)

    def test_shortcut_ports_excluded_from_world_model_plasticity_monitors(self) -> None:
        ag = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(enable_self_meta=True, seed=0),
            stream="v43_shortcut_excl_ut",
        )
        ctrl = ag.agent.plasticity_ctrl
        assert ctrl is not None
        self.assertNotIn("a_reflex", ctrl.monitors)
        self.assertIn("dx0", ctrl.monitors)
        self.assertIn("pain", ctrl.monitors)

    def test_balanced_sign_split_prevents_monoclass_holdout_and_zero_leakage(self) -> None:
        ids = np.arange(40, dtype=np.float64)
        y = np.where(ids < 10.0, 3.0, -1.2)
        mat = {"id": ids, "feat": np.sin(ids)}
        res = _split_balanced_sign(mat, y, y.copy(), max_rows=32)
        self.assertIsNotNone(res)
        mat_tr, y_tr, _, mat_va, y_va = res
        self.assertTrue(np.any(y_va > 0.0))
        self.assertTrue(np.any(y_va <= 0.0))
        self.assertTrue(np.any(y_tr > 0.0))
        self.assertTrue(np.any(y_tr <= 0.0))
        self.assertEqual(set(mat_tr["id"].tolist()) & set(mat_va["id"].tolist()), set())
        self.assertIsNone(_split_balanced_sign({"id": ids}, np.full(40, -1.0), np.full(40, -1.0), max_rows=32))

    def test_persistent_shared_meta_transfers_across_tasks(self) -> None:
        rng = np.random.default_rng(77)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y0", "y1"),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=77),
            seed=77,
        )
        for phase in range(4):
            for _ in range(110):
                x = rng.uniform(-1.0, 1.0, size=6)
                if phase == 0:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                elif phase == 1:
                    y0, y1 = x[2] ** 2 - 0.5 * x[4], abs(x[0] - x[5])
                elif phase == 2:
                    y0, y1 = abs(x[1] + x[3]), x[4] * x[5]
                else:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                ag.settle(ag.predict(x), {"y0": float(y0), "y1": float(y1)})

        assert ag.plasticity_ctrl is not None
        shared_meta = ag.plasticity_ctrl.meta
        self.assertGreaterEqual(len(shared_meta.active_meta_rules()), 1)

        ag2 = UnifiedControlAgent(
            obs_dim=3,
            action_space=(0, 1),
            config=UnifiedControlConfig(enable_self_meta=True, seed=3),
            stream="v43_shared_meta_ut",
            shared_meta=shared_meta,
        )
        assert ag2.agent.plasticity_ctrl is not None
        self.assertIs(ag2.agent.plasticity_ctrl.meta, shared_meta)
        self.assertGreaterEqual(len(ag2.agent.plasticity_ctrl.meta.active_meta_rules()), 1)
        self.assertGreaterEqual(ag2.agent.plasticity_ctrl.plasticity["dx0"], 0.20)


if __name__ == "__main__":
    unittest.main()
