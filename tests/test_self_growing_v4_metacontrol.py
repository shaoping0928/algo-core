"""Unit tests for F1-causal self-monitoring and self-grown Tape meta-control."""
from __future__ import annotations

import unittest

import numpy as np

from core.self_growing.v4 import UnifiedSelfGrowingAgent
from core.self_growing.v4.metacontrol import (
    INTERNAL_FEATURE_NAMES,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
    _scale_voc,
)
from probes.self_growing.v4_metacontrol_validation import _run_track2_block, run_track1_seed


class TestMetaControl(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
