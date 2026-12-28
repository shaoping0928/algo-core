"""Unit tests for F1-causal self-monitoring and self-grown Tape meta-control."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import SelfPlasticityConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.graph import GraphNode
from core.self_growing.v4.metacontrol import (
    INTERNAL_FEATURE_NAMES,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
    _scale_voc,
)
from probes.self_growing.v4_metacontrol_validation import _run_track2_block, run_track1_seed


class TestMetaControl(unittest.TestCase):
    def test_next_window_keeps_decision_inputs_through_subsequent_settle(self) -> None:
        ag = UnifiedSelfGrowingAgent(
            ["x"], ("y",), enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=1, probe_eps=0.0),
        )
        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        ag.settle(ag.predict([0.0]), 0.0)
        obs = ctrl.monitors["y"].observe([0.0])
        self.assertEqual(ctrl._win_obs["y"], obs)
        self.assertEqual(ctrl.meta.meta_agent.kernel.step_clock, 0)
        ctrl.record_task_feedback("y", 0.5)
        ag.settle(ag.predict([500.0]), 500.0)
        self.assertEqual(ctrl.meta._replay_frames[-1][0], obs)
        self.assertEqual(ctrl.meta.meta_agent.kernel.step_clock, 1)
        self.assertNotEqual(ctrl._win_obs["y"], obs)

    def test_delayed_forecast_survives_save_and_only_original_rules_get_credit(self) -> None:
        meta = MetaControlAgent()
        ag = meta.meta_agent

        def install(nid: str, status: str) -> None:
            expr = ExprNode("var", "int_novelty")
            prog = RuleProgram.compile(expr, limit=64)
            ref = ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target="meta_voc")
            ag.graph.register_node(GraphNode(
                node_id=nid, target_port="meta_voc", program=prog, image=prog.tape,
                deps=("int_novelty",), edit_kind="compose", origin_ref=ref,
                canonical_key=nid, expr_tree=expr, status=status,
            ))

        install("first", "consolidated")
        obs = {"int_novelty": 0.8}
        prediction = meta.start_window("y", obs)
        self.assertAlmostEqual(prediction, 0.8)
        key = meta._open_decisions["y"]
        meta.record_delayed_think(obs, edit_cost=0.4, royalty_gain=0.0, burst_key="y")
        obs["int_novelty"] = 0.0
        ag.graph.nodes["first"].status = "archived"
        install("later", "consolidated")
        install("shadow", "shadow")
        with tempfile.TemporaryDirectory() as td:
            ckpt = meta.save(Path(td) / "meta.json")
            restored = MetaControlAgent.load(ckpt)
        for candidate in (meta, restored):
            agent = candidate.meta_agent
            before = agent.kernel.total_cost_spent
            rep, = candidate.credit_pending_burst(1.0, allow_meta_edits=False, burst_key="y")
            target = _scale_voc(1.0 - 0.25 * 0.4, 0.25, 3.0)
            self.assertEqual(rep["chosen_nodes"]["meta_voc"], "first")
            self.assertAlmostEqual(rep["residuals"]["meta_voc"], target - prediction)
            self.assertAlmostEqual(candidate._replay_frames[-1][0]["int_novelty"], 0.8)
            self.assertEqual(agent.graph.nodes["shadow"].shadow_trials, 0)
            self.assertEqual(agent.graph.nodes["later"].live_uses, 0)
            self.assertEqual(agent.kernel.total_cost_spent, before)
            self.assertEqual(agent.kernel.step_clock, 1)
            with self.assertRaises(RuntimeError):
                agent.kernel.resume_delayed(key)

    def test_expired_and_flushed_costs_keep_their_own_observations(self) -> None:
        for win in (3, 5):
            meta = MetaControlAgent(MetaControlConfig(credit_window=win))
            for i in range(3):
                meta.record_delayed_think(
                    {"int_novelty": 0.1 * i, "int_fail_streak": float(i == 2)},
                    edit_cost=0.4 * (i + 1), royalty_gain=0.0,
                )
            self.assertEqual(meta.settled_count, int(win == 3))
            meta.flush_exhausted_bursts()
            self.assertEqual(meta.settled_count, 3)
            for i, (obs, target) in enumerate(meta._replay_frames):
                self.assertAlmostEqual(obs["int_novelty"], 0.1 * i)
                self.assertEqual(obs["int_fail_streak"], float(i == 2))
                self.assertAlmostEqual(target, _scale_voc(-0.1 * (i + 1), 0.25, 3.0))
            self.assertFalse(meta.meta_agent.kernel._deferred)

    def test_skipped_and_expired_probes_release_receipts(self) -> None:
        meta = MetaControlAgent(MetaControlConfig(credit_window=3))
        for _ in range(10):
            meta.record_probe_pending({}, edit_cost=0.1)
            meta.record_delayed_think({}, edit_cost=0.1, royalty_gain=0.0)
            meta.start_window("other", {})
        self.assertEqual(len(meta.meta_agent.kernel._deferred), 3 + 2 + 1)
        self.assertFalse(meta.clone_frozen().meta_agent.kernel._deferred)
        meta.reset_bursts()
        self.assertFalse(meta.meta_agent.kernel._deferred)

    def test_decision_target_uses_net_cost_and_retains_credit_amplitude(self) -> None:
        meta = MetaControlAgent(MetaControlConfig(
            decision_target=True, credit_decay=0.5, cost_weight=0.25,
        ))
        for _ in range(2):
            meta.record_delayed_think({}, edit_cost=1.0, royalty_gain=0.0)
        reports = meta.record_delayed_think({}, edit_cost=1.0, royalty_gain=0.8)
        for rep, expected in zip(reports, (-0.05, 0.15, 0.55), strict=True):
            self.assertAlmostEqual(rep["realized_voc"], expected)
            self.assertEqual(np.sign(rep["target_voc"]), np.sign(expected))
            self.assertLessEqual(abs(rep["target_voc"]), 1.0)
        self.assertLess(reports[1]["target_voc"], reports[2]["target_voc"])
        flat, = meta.record_delayed_think({}, edit_cost=1.0, royalty_gain=0.25)
        self.assertEqual(flat["target_voc"], 0.0)

    def test_f1_causality_and_unsettled_fast_steps_do_not_leak(self) -> None:
        meta = MetaControlAgent(MetaControlConfig(seed=11))
        obs = {k: 0.25 for k in INTERNAL_FEATURE_NAMES}
        _, fr1, _ = meta.decide(obs, arm="grown_meta", training=True)
        with self.assertRaises(RuntimeError):
            meta.decide(obs, arm="grown_meta", training=True)

        mean_before = meta.meta_agent.graph.port_mean["meta_voc"]
        err_before = meta.meta_agent.graph.port_err_ema["meta_voc"]
        rep = meta.settle_decision(fr1, did_think=False, realized_voc=999.0, allow_meta_edits=True)
        self.assertEqual(rep["residuals"], {})
        self.assertEqual(meta.meta_agent.graph.history[-1].targets, {})
        self.assertEqual(meta.meta_agent.graph.port_mean["meta_voc"], mean_before)
        self.assertEqual(meta.meta_agent.graph.port_err_ema["meta_voc"], err_before)

    def test_internal_monitor_is_task_agnostic_and_bounded(self) -> None:
        for nm in INTERNAL_FEATURE_NAMES:
            self.assertTrue(nm.startswith("int_"))
        base = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=7)
        mon = InternalStateMonitor(base, "y")
        rng = np.random.default_rng(7)
        for _ in range(25):
            x = rng.uniform(-0.5, 0.5, size=6)
            fr = base.predict(x)
            # Zero-error settlement populates familiar_obs
            rep = base.settle(fr, {"y": float(fr.formal_preds["y"])}, allow_edits=False)
            mon.record_step(x, fr, rep)

        fam_obs = mon.observe(np.zeros(6))
        ood_obs = mon.observe(np.full(6, 3.0))
        self.assertLess(fam_obs["int_novelty"], ood_obs["int_novelty"])
        for vec in (fam_obs, ood_obs):
            self.assertEqual(set(vec.keys()), set(INTERNAL_FEATURE_NAMES))
            self.assertTrue(0.0 <= vec["int_err_ratio"] <= 2.5)
            self.assertTrue(0.0 <= vec["int_surprise"] <= 3.0)
            self.assertTrue(0.0 <= vec["int_disagreement"] <= 3.0)
            self.assertTrue(0.0 <= vec["int_novelty"] <= 1.0)
            self.assertTrue(0.0 <= vec["int_fail_streak"] <= 1.5)
            self.assertIn(vec["int_has_active"], (0.0, 1.0))
            self.assertTrue(0.0 <= vec["int_tail_err"] <= 3.0)

    def test_force_think_bypasses_hardcoded_idle_shortcut_without_affecting_default(self) -> None:
        base = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), min_history=10, seed=3)
        rng = np.random.default_rng(3)
        for _ in range(25):
            x = rng.normal(size=2)
            fr = base.predict(x)
            base.settle(fr, {"y": float(fr.formal_preds["y"])}, allow_edits=False)

        cost_before = base.kernel.total_cost_spent
        act_default, prop_default = base.editor.maybe_edit_port("y")
        self.assertEqual(act_default, "idle")
        self.assertIsNone(prop_default)
        self.assertEqual(base.kernel.total_cost_spent, cost_before)

        act_forced, _ = base.editor.maybe_edit_port("y", force_think=True)
        self.assertNotEqual(act_forced, "idle")
        self.assertGreater(base.kernel.total_cost_spent, cost_before)

    def test_track1_meta_rule_grows_on_tape_and_beats_baselines(self) -> None:
        res = run_track1_seed(401)
        self.assertTrue(res["promoted"], f"Expected meta_voc GraphNode promotion, got {res}")
        arms = res["arms"]
        grown = arms["grown_meta"]["net_utility"]
        for baseline in ("always_fast", "always_think", "random_meta", "permuted_meta"):
            self.assertGreater(
                grown,
                arms[baseline]["net_utility"],
                f"grown_meta ({grown:.4f}) failed to beat {baseline} ({arms[baseline]['net_utility']:.4f})",
            )

    def test_track2_delayed_royalty_and_fail_streak_dynamics(self) -> None:
        base = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=19)
        mon = InternalStateMonitor(base, "y")
        rng = np.random.default_rng(19)
        # Warmup 32 steps on noise so n >= 28 edits actually run across the whole block
        for _ in range(32):
            x = rng.uniform(-1.0, 1.0, size=6)
            fr = base.predict(x)
            rep = base.settle(fr, {"y": float(rng.normal())}, allow_edits=False)
            mon.record_step(x, fr, rep)

        noise_slice = [(rng.uniform(-1.0, 1.0, size=6), float(rng.normal())) for _ in range(20)]
        _, _, edit_cost, voc = _run_track2_block(
            base,
            mon,
            noise_slice,
            want_think=True,
            block_edit_steps=5,
            royalty_horizon=40.0,
            cost_weight=0.25,
        )
        self.assertGreater(edit_cost, 0.0)
        self.assertLess(voc, 0.0)
        streak_before = mon.observe(np.zeros(6))["int_fail_streak"]
        self.assertGreater(streak_before, 0.0)

        mon.record_rest()
        streak_after_rest = mon.observe(np.zeros(6))["int_fail_streak"]
        self.assertGreater(streak_after_rest, 0.0)
        self.assertLess(streak_after_rest, streak_before)

        mon.record_think_outcome(True)
        self.assertEqual(mon.observe(np.zeros(6))["int_fail_streak"], 0.0)

    def test_symlog_voc_preserves_sign_and_value_dominance(self) -> None:
        self.assertEqual(_scale_voc(0.0, 0.20, 3.0), 0.0)
        pos_big = _scale_voc(10.0, 0.20, 3.0)
        neg_fail = _scale_voc(-0.20, 0.20, 3.0)
        neg_fam = _scale_voc(-0.10, 0.20, 3.0)
        self.assertEqual(pos_big, 3.0)
        self.assertLess(neg_fail, 0.0)
        self.assertLess(neg_fam, -0.35)
        # Skew reduced from 100:1 down to <= 8:1 while 1 big promotion outweighs 3 failures
        self.assertLess(abs(pos_big / neg_fam), 8.0)
        self.assertGreater(pos_big + 3.0 * neg_fail, 0.0)

    def test_delayed_think_burst_backflows_royalty_and_ages_out_noise(self) -> None:
        meta = MetaControlAgent(MetaControlConfig(credit_window=4, credit_decay=0.70, cost_weight=0.25, seed=21))
        obs_novel = {k: 1.0 for k in INTERNAL_FEATURE_NAMES}
        # Two unproductive blocks then 1 promotion -> all 3 backfilled with strictly positive meta_voc
        meta.record_delayed_think(obs_novel, edit_cost=0.4, royalty_gain=0.0, is_mastered=False, allow_meta_edits=False)
        meta.record_delayed_think(obs_novel, edit_cost=0.4, royalty_gain=0.0, is_mastered=False, allow_meta_edits=False)
        reps = meta.record_delayed_think(
            obs_novel, edit_cost=0.4, royalty_gain=4.0, is_mastered=False, allow_meta_edits=False
        )
        self.assertEqual(len(reps), 3)
        settled_vocs = [h.targets["meta_voc"] for h in meta.meta_agent.graph.history[-3:]]
        self.assertTrue(all(v > 0.0 for v in settled_vocs))
        self.assertLess(settled_vocs[0], settled_vocs[2])

        # Four unresolved noise blocks -> oldest block ages out strictly negative
        before_len = len(meta.meta_agent.graph.history)
        for step in range(4):
            out = meta.record_delayed_think(
                obs_novel, edit_cost=0.8, royalty_gain=0.0, is_mastered=False, allow_meta_edits=False
            )
            if step < 3:
                self.assertEqual(out, [])
            else:
                self.assertEqual(len(out), 1)
        self.assertEqual(len(meta.meta_agent.graph.history), before_len + 1)
        self.assertLess(meta.meta_agent.graph.history[-1].targets["meta_voc"], 0.0)

    def test_int_res_struct_separates_hard_structure_from_pure_noise(self) -> None:
        ag_hard = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), seed=31)
        mon_hard = InternalStateMonitor(ag_hard, "y")
        rng = np.random.default_rng(31)
        for _ in range(30):
            x = rng.uniform(-1.5, 1.5, size=2)
            y = float(2.0 * abs(x[0] - x[1]) + 0.5 * x[0] * x[1])
            fr = ag_hard.predict(x)
            rep = ag_hard.settle(fr, y, allow_edits=False)
            mon_hard.record_step(x, fr, rep)
        obs_hard = mon_hard.observe(np.zeros(2))
        self.assertGreater(obs_hard["int_res_struct"], 0.45)

        ag_noise = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), seed=32)
        mon_noise = InternalStateMonitor(ag_noise, "y")
        for _ in range(30):
            x = rng.uniform(-1.5, 1.5, size=2)
            y = float(rng.normal(0.0, 1.0))
            fr = ag_noise.predict(x)
            rep = ag_noise.settle(fr, y, allow_edits=False)
            mon_noise.record_step(x, fr, rep)
        obs_noise = mon_noise.observe(np.zeros(2))
        self.assertLess(obs_noise["int_res_struct"], 0.25)

        # Mastered errors -> int_res_struct returns 0.0
        ag_noise.graph.port_err_ema["y"] = 0.01
        ag_noise.graph.port_base_err_ema["y"] = 1.0
        self.assertEqual(mon_noise.observe(np.zeros(2))["int_res_struct"], 0.0)


if __name__ == "__main__":
    unittest.main()
