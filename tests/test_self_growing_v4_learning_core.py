"""Unit tests for v4.7 persistent foundational LearningCore (Meta-Plasticity + Strategy + Motifs)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import (
    EDIT_CONTEXT_NAMES,
    ContextualMetaStrategy,
    LearningCore,
    LiftedMotifBank,
    SelfPlasticityConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
    compute_edit_context,
)


class TestV4LearningCore(unittest.TestCase):
    def test_lifted_motif_bank_harvests_deidentified_motifs_and_accelerates_new_variable_slots(self) -> None:
        bank = LiftedMotifBank(max_motifs=16)
        proven_expr = ExprNode(
            "call",
            "add",
            (
                ExprNode(
                    "call",
                    "mul",
                    (
                        ExprNode("const", 1.8),
                        ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x3"))),)),
                    ),
                ),
                ExprNode("call", "mul", (ExprNode("const", -0.6), ExprNode("var", "x2"))),
            ),
        )
        mids = bank.harvest_from_expr(proven_expr)
        self.assertGreaterEqual(len(mids), 1)
        expr_strs = [m.body.format() for m in bank.motifs.values()]
        self.assertTrue(any("abs(sub($0, $1))" in s for s in expr_strs), msg=f"got {expr_strs}")

        # Now apply this bank to an unseen 8D agent with completely renamed inputs z0..z7
        core = LearningCore(motifs=bank)
        ag = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=20,
            seed=5,
            learning_core=core,
        )
        rng = np.random.default_rng(5)
        for _ in range(44):
            z = rng.uniform(-1.3, 1.3, size=8)
            y = float(2.2 * abs(z[5] - z[2]) - 0.9 * z[7])
            ag.settle(ag.predict(z), y, allow_edits=False)

        cand = ag.editor._edit_compose("y")
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertIn("abs", cand.display())
        self.assertIn("z5", cand.deps)
        self.assertIn("z2", cand.deps)
        self.assertIn(cand.node_id, ag.editor.pending_motifs)

    def test_contextual_meta_strategy_learns_context_to_action_mapping_from_zero_prior(self) -> None:
        strat = ContextualMetaStrategy()
        for w in strat.weights.values():
            self.assertEqual(float(np.max(np.abs(w))), 0.0)

        ctx_drift = np.array([1.0, 1.0, 0.4, 0.0, 0.9, 0.2], dtype=np.float64)
        ctx_bimodal = np.array([1.0, 1.0, 0.4, 1.0, 0.0, 0.8], dtype=np.float64)

        for _ in range(25):
            strat.update("wire_prev", ctx_drift, 0.45)
            strat.update("compose", ctx_drift, -0.05)
            strat.update("branch", ctx_bimodal, 0.45)
            strat.update("wire_prev", ctx_bimodal, -0.05)

        sc_drift = strat.predict_scores(ctx_drift, ("compose", "branch", "wire_prev"))
        sc_bimodal = strat.predict_scores(ctx_bimodal, ("compose", "branch", "wire_prev"))
        self.assertGreater(sc_drift["wire_prev"], sc_drift["branch"])
        self.assertGreater(sc_drift["wire_prev"], sc_drift["compose"])
        self.assertGreater(sc_bimodal["branch"], sc_bimodal["wire_prev"])
        self.assertEqual(len(ctx_drift), len(EDIT_CONTEXT_NAMES))

    def test_learning_core_save_load_roundtrip_and_clone_isolation(self) -> None:
        core = LearningCore()
        bank_expr = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "a"), ExprNode("var", "b"))),))
        mids = core.motifs.harvest_from_expr(bank_expr)
        self.assertTrue(len(mids) >= 1)
        core.motifs.record_outcome(mids[0], True, 0.35)
        ctx = np.array([1.0, 0.0, 0.8, 0.0, 0.1, 0.2], dtype=np.float64)
        core.strategy.update("compose", ctx, 0.4)
        core.tasks_trained = 3

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "core.json"
            core.save(p)
            loaded = LearningCore.load(p)

        self.assertEqual(loaded.tasks_trained, 3)
        self.assertEqual(set(loaded.motifs.motifs.keys()), set(core.motifs.motifs.keys()))
        self.assertAlmostEqual(loaded.motifs.motifs[mids[0]].net_gain, 0.35, places=9)
        np.testing.assert_allclose(loaded.strategy.weights["compose"], core.strategy.weights["compose"], atol=1e-12)

        cloned = loaded.clone(seed_offset=11)
        cloned.strategy.update("branch", ctx, 0.9)
        cloned.motifs.record_outcome(mids[0], False, -0.5)
        self.assertAlmostEqual(loaded.motifs.motifs[mids[0]].net_gain, 0.35, places=9)
        self.assertEqual(loaded.strategy.pulls["branch"], 0)

    def test_learning_core_on_pure_noise_maintains_zero_false_promotions(self) -> None:
        core = LearningCore()
        core.motifs.harvest_from_expr(
            ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        )
        ctx = np.array([1.0, 0.0, 0.9, 0.0, 0.0, 0.1], dtype=np.float64)
        for _ in range(15):
            core.strategy.update("compose", ctx, 0.35)

        rng = np.random.default_rng(17)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(seed=17),
            seed=17,
            learning_core=core.clone(),
        )
        promoted_any = False
        for _ in range(120):
            x = rng.normal(0.0, 1.0, size=6)
            y = float(rng.normal(0.0, 1.0))
            rep = ag.settle(ag.predict(x), y)
            if rep.get("promoted"):
                promoted_any = True
        self.assertFalse(promoted_any)
        self.assertEqual(len(ag.graph.active_nodes("y")), 0)

    def test_agent_with_learning_core_checkpoint_resume_bit_for_bit(self) -> None:
        core = LearningCore()
        rng = np.random.default_rng(9)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y",),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(seed=9),
            seed=9,
            learning_core=core,
        )
        for _ in range(90):
            x = rng.uniform(-1.3, 1.3, size=6)
            y = float(1.7 * abs(x[0] - x[3]) - 0.5 * x[2])
            ag.settle(ag.predict(x), y)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ag_lc.json"
            ag.save(ckpt)
            ag_resumed = UnifiedSelfGrowingAgent.load(ckpt)

        self.assertIsNotNone(ag_resumed.learning_core)
        assert ag_resumed.learning_core is not None and ag_resumed.plasticity_ctrl is not None
        self.assertIs(ag_resumed.learning_core.meta, ag_resumed.plasticity_ctrl.meta)
        self.assertGreaterEqual(len(compute_edit_context(ag_resumed.graph, "y")), 6)

        for t in range(30):
            x = rng.uniform(-1.3, 1.3, size=6)
            y = float(1.7 * abs(x[0] - x[3]) - 0.5 * x[2])
            fr1 = ag.predict(x)
            fr2 = ag_resumed.predict(x)
            self.assertAlmostEqual(fr1.formal_preds["y"], fr2.formal_preds["y"], places=12, msg=f"step={t}")
            ag.settle(fr1, y)
            ag_resumed.settle(fr2, y)

    def test_meta_strategy_ignores_empty_proposals_and_never_starves_other_actions(self) -> None:
        from collections import Counter

        core = LearningCore()
        rng = np.random.default_rng(101)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y",),
            min_history=20,
            seed=101,
            learning_core=core,
        )
        # Pure noise: maybe_edit_port may try and produce proposed=None, which must NOT pollute meta_strategy
        for _ in range(70):
            x = rng.normal(0.0, 1.0, size=6)
            y = float(rng.normal(0.0, 1.0))
            fr = ag.predict(x)
            ag.settle(fr, y, allow_edits=True)
        self.assertEqual(core.strategy.total_pulls(), 0)

        # Extreme prior skew favoring wire_prev (+1.5) over compose/branch (-1.5) must still sample them
        for _ in range(15):
            ctx = np.array([1.0, 1.0, 0.5, 0.0, 0.8, 0.3], dtype=np.float64)
            core.strategy.update("wire_prev", ctx, 1.5)
            core.strategy.update("compose", ctx, -0.5)
            core.strategy.update("branch", ctx, -0.5)
        counts = Counter(
            ag.scheduler.choose_action("y", ("compose", "branch", "wire_prev", "tune"), context=ctx)
            for _ in range(200)
        )
        self.assertGreaterEqual(counts["compose"], 4)
        self.assertGreaterEqual(counts["branch"], 4)

    def test_contextual_meta_strategy_grows_native_tape_rules_and_protects_steady_state(self) -> None:
        strat = ContextualMetaStrategy(seed=13)
        ctx_drift = np.array([1.0, 1.0, 0.4, 0.0, 0.9, 0.2], dtype=np.float64)
        ctx_bimodal = np.array([1.0, 1.0, 0.4, 1.0, 0.0, 0.8], dtype=np.float64)

        for _ in range(30):
            strat.update("wire_prev", ctx_drift, 0.45)
            strat.update("wire_prev", ctx_bimodal, -0.05)

        rules = strat.active_rules()
        self.assertIn("wire_prev", rules)
        self.assertGreaterEqual(len(rules["wire_prev"]), 1)
        self.assertGreaterEqual(strat.strategy_agent.graph.nodes[rules["wire_prev"][0]["node_id"]].live_uses, 1)

        # Steady-state protection keeps consolidated rule active under stable consistent outcomes
        self.assertTrue(any(r["status"] == "consolidated" for r in rules["wire_prev"]))

    def test_lifted_motif_bank_filters_linear_wrappers_and_enforces_f4_f5_lifecycle(self) -> None:
        bank = LiftedMotifBank(max_motifs=16)
        linear_wrapper = ExprNode(
            "call",
            "add",
            (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))), ExprNode("var", "x0")),
        )
        self.assertEqual(bank.harvest_from_expr(linear_wrapper), [])

        nl_good = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        nl_bad = ExprNode("call", "sq", (ExprNode("call", "sub", (ExprNode("var", "x2"), ExprNode("var", "x3"))),))
        good_ids = bank.harvest_from_expr(nl_good)
        bad_ids = bank.harvest_from_expr(nl_bad)
        self.assertTrue(good_ids and bad_ids)
        gid, bid = good_ids[0], bad_ids[0]

        for _ in range(3):
            bank.record_outcome(gid, True, 0.35)
        self.assertEqual(bank.motifs[gid].status, "consolidated")

        for _ in range(4):
            bank.record_outcome(bid, False, -0.02)
        self.assertEqual(bank.motifs[bid].status, "dormant")
        self.assertNotIn(bid, [m.motif_id for m in bank.top_motifs(16)])

    def test_prepopulated_8d_pure_noise_keeps_zero_false_promotions_across_seeds(self) -> None:
        core = LearningCore()
        core.motifs.harvest_from_expr(
            ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        )
        core.motifs.harvest_from_expr(
            ExprNode("call", "add", (ExprNode("call", "sq", (ExprNode("var", "x0"),)), ExprNode("var", "x1")))
        )
        ctx = np.array([1.0, 0.0, 0.9, 0.0, 0.0, 0.1], dtype=np.float64)
        for _ in range(20):
            core.strategy.update("compose", ctx, 0.4)
            core.strategy.update("branch", ctx, 0.35)

        for seed in (10, 11, 17):
            rng = np.random.default_rng(7000 + seed)
            ag = UnifiedSelfGrowingAgent(
                [f"x{i}" for i in range(8)],
                ("y",),
                max_history=160,
                enable_self_meta=True,
                plasticity_config=SelfPlasticityConfig(seed=seed),
                seed=seed,
                learning_core=core.clone(seed_offset=seed),
            )
            promoted = 0
            for _ in range(120):
                x = rng.normal(0.0, 1.0, size=8)
                y = float(rng.normal(0.0, 1.0))
                rep = ag.settle(ag.predict(x), y)
                promoted += len(rep.get("promoted", ()))
            self.assertEqual(promoted, 0, msg=f"seed={seed} false promoted on 8D noise")
            self.assertEqual(len(ag.graph.active_nodes("y")), 0)

    def test_meta_control_achieves_healthy_4quad_and_positive_mid_unconverged(self) -> None:
        core = LearningCore()
        rng = np.random.default_rng(2028)
        in_names = [f"x{i}" for i in range(6)]
        phases = [
            ("poly", 160),
            ("noise", 180),
            ("abs_diff", 160),
            ("noise", 180),
            ("poly", 160),
            ("noise", 180),
        ]
        for idx, (kind, steps) in enumerate(phases):
            ag = UnifiedSelfGrowingAgent(
                in_names,
                ("y",),
                max_history=160,
                enable_self_meta=True,
                plasticity_config=SelfPlasticityConfig(seed=20 + idx),
                seed=20 + idx,
                learning_core=core,
            )
            for _ in range(steps):
                if kind == "noise":
                    x = rng.normal(0.0, 1.0, size=6)
                    y = float(rng.normal(0.0, 1.0))
                elif kind == "poly":
                    x = rng.uniform(-1.3, 1.3, size=6)
                    y = float(1.4 * x[0] - 0.9 * x[1] + 0.8 * (x[2] ** 2))
                else:
                    x = rng.uniform(-1.3, 1.3, size=6)
                    y = float(1.8 * abs(x[0] - x[3]) - 0.6 * x[2])
                ag.settle(ag.predict(x), y)

        health = audit_meta_rules(core.meta)
        self.assertTrue(health.get("has_rules"), msg=f"missing meta rules: {health}")
        self.assertTrue(health.get("healthy_4quad"), msg=f"expected healthy_4quad=True, got {health}")
        self.assertGreater(health["voc_novel"], 0.0)
        self.assertLess(health["voc_familiar"], health["voc_novel"])
        self.assertLess(health["voc_noise"], 0.0)
        self.assertGreater(health["voc_mid"], 0.0)

    def test_epistemic_familiarity_eviction_and_fam_neg_throttling(self) -> None:
        from core.self_growing.v4.metacontrol import InternalStateMonitor, MetaControlAgent

        ag = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), enable_self_meta=True, seed=33)
        mon = InternalStateMonitor(ag, "y")
        x_pt = np.array([0.8, -0.4], dtype=np.float64)
        fr = ag.predict(x_pt)
        ag.settle(fr, float(fr.formal_preds["y"]), allow_edits=False)
        ag.graph.port_base_err_ema["y"] = 1.0

        mon.record_step(x_pt, fr, {"formal_errs": {"y": 0.05}})
        nov_fam = mon.observe(x_pt)["int_novelty"]
        self.assertLess(nov_fam, 0.20)

        # Sudden large error on that exact state must evict it from _familiar_obs
        mon.record_step(x_pt, fr, {"formal_errs": {"y": 0.90}})
        nov_evicted = mon.observe(x_pt)["int_novelty"]
        self.assertGreater(nov_evicted, 0.80)

        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        fam_obs = {
            "int_err_ratio": 0.02,
            "int_surprise": 0.40,
            "int_disagreement": 0.01,
            "int_novelty": 0.05,
            "int_fail_streak": 0.00,
            "int_has_active": 1.00,
            "int_tail_err": 0.05,
        }
        fr_m = ctrl.meta.meta_agent.predict(fam_obs)
        ctrl.meta.settle_decision(fr_m, did_think=True, realized_voc=-0.35, allow_meta_edits=False)
        self.assertGreater(ctrl.meta.fam_neg_count, 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "meta_fam.json"
            ctrl.meta.save(p)
            loaded_m = MetaControlAgent.load(p)
            self.assertEqual(loaded_m.fam_neg_count, ctrl.meta.fam_neg_count)

        # When fam_neg_count saturates (>= max(24, 2 * pos_count)), controller throttles redundant mastered negatives
        ctrl.meta.pos_count = 4
        ctrl.meta.fam_neg_count = 30
        ctrl.monitors["y"]._settled_errs = [0.02] * 16
        ag.graph.port_err_ema["y"] = 0.02
        ag.graph.port_base_err_ema["y"] = 1.0
        # Ensure active node exists so mon.is_converged() == True
        from core.self_growing.operators import ExprNode
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode

        prog = RuleProgram.compile(ExprNode("const", 0.0), limit=32)
        o_ref = ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target="n_dummy")
        ag.graph.register_node(
            GraphNode(
                node_id="n_dummy",
                target_port="y",
                program=prog,
                image=prog.tape,
                deps=(),
                edit_kind="compose",
                origin_ref=o_ref,
                canonical_key="const_0",
                expr_tree=ExprNode("const", 0.0),
                status="consolidated",
            )
        )
        ag.graph.invalidate_topo()

        for step_idx in range(30):
            ctrl.plasticity["y"] = 0.35
            x = np.array([0.1 * (step_idx % 3), 0.2], dtype=np.float64)
            f = ag.predict(x)
            ag.settle(f, float(f.formal_preds["y"]), allow_edits=False)
            ag.kernel.charge_cost(0.05, phase="edit", kind="compose", target="y")
            ctrl.on_settle("y", x, f, {"formal_errs": {"y": 0.01}, "promoted": (), "edit_outcomes": ()})
        self.assertGreater(ctrl.throttled_saturated_negatives, 0)

    def test_task_free_replay_guard_protects_consolidated_meta_and_roundtrips(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode
        from core.self_growing.v4.metacontrol import INTERNAL_FEATURE_NAMES, MetaControlAgent, MetaControlConfig

        meta = MetaControlAgent(MetaControlConfig(seed=41))
        # Seed a healthy consolidated rule: positive when tail_err > 0.50 else negative
        good_expr = ExprNode("var", "int_tail_err")
        prog_good = RuleProgram.compile(good_expr, scale=1.5, bias=-0.75, limit=64)
        o_good = meta.meta_agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target="n_good")
        nd_good = GraphNode(
            node_id="n_good",
            target_port="meta_voc",
            program=prog_good,
            image=prog_good.tape,
            deps=("int_tail_err",),
            edit_kind="compose",
            origin_ref=o_good,
            canonical_key="good_tail",
            expr_tree=good_expr,
            scale=1.5,
            bias=-0.75,
            status="consolidated",
        )
        self.assertTrue(meta.meta_agent.graph.register_node(nd_good))
        meta.meta_agent.graph.invalidate_topo()

        for i in range(10):
            pos_o = {k: 0.2 for k in INTERNAL_FEATURE_NAMES}
            pos_o["int_tail_err"] = 1.4
            pos_o["int_err_ratio"] = 0.8
            pos_o["int_fail_streak"] = 0.0
            meta._record_replay_frame(pos_o, 1.35)

            neg_o = {k: 0.05 for k in INTERNAL_FEATURE_NAMES}
            neg_o["int_tail_err"] = 0.05
            neg_o["int_err_ratio"] = 0.02
            neg_o["int_fail_streak"] = 0.0
            meta._record_replay_frame(neg_o, -0.65)

        good_stats = meta._eval_node_on_replay("n_good")
        self.assertIsNotNone(good_stats)
        assert good_stats is not None
        self.assertEqual(good_stats[1], 1.0)

        # Add a locally winning but globally broken shadow rule (const +1.8), let it pass F4 locally,
        # and verify the task-free replay guard blocks it from corrupting the consolidated rule
        bad_expr = ExprNode("const", 1.8)
        prog_bad = RuleProgram.compile(bad_expr, scale=1.0, bias=0.0, limit=32)
        o_bad = meta.meta_agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target="n_bad")
        nd_bad = GraphNode(
            node_id="n_bad",
            target_port="meta_voc",
            program=prog_bad,
            image=prog_bad.tape,
            deps=(),
            edit_kind="compose",
            origin_ref=o_bad,
            canonical_key="bad_const",
            expr_tree=bad_expr,
            status="shadow",
            shadow_trials=5,
            shadow_err_sum=0.25,
            shadow_ref_err_sum=4.0,
            shadow_util_gain_sum=3.75,
            shadow_gains=[0.75] * 5,
        )
        self.assertTrue(meta.meta_agent.graph.register_node(nd_bad))
        meta.meta_agent.graph.invalidate_topo()

        obs_p = {k: 0.2 for k in INTERNAL_FEATURE_NAMES}
        obs_p["int_tail_err"] = 1.4
        obs_p["int_err_ratio"] = 0.8
        obs_p["int_fail_streak"] = 0.0
        fr = meta.meta_agent.predict(obs_p)
        meta.settle_decision(fr, did_think=True, realized_voc=1.5, allow_meta_edits=False)
        self.assertEqual(meta.meta_agent.graph.nodes["n_good"].status, "consolidated")
        self.assertFalse(meta.meta_agent.graph.nodes["n_bad"].is_active)
        self.assertEqual(meta.meta_agent.graph.nodes["n_bad"].status, "archived")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "meta_replay.json"
            meta.save(p)
            loaded = MetaControlAgent.load(p)
            self.assertEqual(len(loaded._replay_frames), len(meta._replay_frames))

    def test_internal_cognitive_observables_distinguish_partial_mastery_from_noise(self) -> None:
        from core.self_growing.v4.metacontrol import InternalStateMonitor

        ag = UnifiedSelfGrowingAgent(["x0"], ("y",), seed=55)
        mon = InternalStateMonitor(ag, "y")
        ag.graph.port_base_err_ema["y"] = 1.0

        # 1. Converged regime: high acc_rate, near-zero conf_gap
        mon._settled_errs = [0.04] * 24
        obs_conv = mon.observe()
        self.assertGreaterEqual(obs_conv["int_acc_rate"], 0.90)
        self.assertLessEqual(obs_conv["int_conf_gap"], 0.10)

        # 2. Bimodal partial mastery (2/3 mastered, 1/3 unsolved outliers): high acc_rate AND high conf_gap
        mon._settled_errs = [0.04] * 20 + [1.80] * 4
        obs_part = mon.observe()
        self.assertGreaterEqual(obs_part["int_acc_rate"], 0.70)
        self.assertGreaterEqual(obs_part["int_conf_gap"], 1.20)

        # 3. Uniform pure noise: low acc_rate, small conf_gap
        mon._settled_errs = [0.95] * 24
        obs_noise = mon.observe()
        self.assertLessEqual(obs_noise["int_acc_rate"], 0.10)
        self.assertLessEqual(obs_noise["int_conf_gap"], 0.25)

    def test_myelinated_consolidated_motif_fast_path_and_2d_pairing(self) -> None:
        bank = LiftedMotifBank(max_motifs=16)
        proven = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        mids = bank.harvest_from_expr(proven)
        self.assertTrue(len(mids) >= 1)
        mid = mids[0]
        for _ in range(3):
            bank.record_outcome(mid, True, 0.45)
        self.assertEqual(bank.motifs[mid].status, "consolidated")
        self.assertEqual(len(bank.consolidated_motifs()), 1)

        core = LearningCore(motifs=bank)
        ag_fast = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=20,
            seed=7,
            learning_core=core,
        )
        ag_cold = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=20,
            seed=7,
            learning_core=None,
        )
        rng = np.random.default_rng(77)
        for _ in range(52):
            z = rng.uniform(-1.3, 1.3, size=8)
            y = float(2.1 * abs(z[5] - z[2]) - 0.8 * z[7])
            ag_fast.settle(ag_fast.predict(z), y, allow_edits=False)
            ag_cold.settle(ag_cold.predict(z), y, allow_edits=False)

        cost_before = ag_fast.kernel.total_cost_spent
        cand = ag_fast.editor._edit_compose("y")
        fast_edit_cost = ag_fast.kernel.total_cost_spent - cost_before
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertIn("z5", cand.deps)
        self.assertIn("z2", cand.deps)
        self.assertIn("z7", cand.deps)
        self.assertEqual(ag_fast.editor.pending_motifs.get(cand.node_id), mid)

        cold_before = ag_cold.kernel.total_cost_spent
        ag_cold.editor._edit_compose("y")
        cold_edit_cost = ag_cold.kernel.total_cost_spent - cold_before
        self.assertLess(fast_edit_cost, cold_edit_cost)

    def test_p0_1_credit_assignment_keyed_by_entity_id(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode

        core = LearningCore(strategy=ContextualMetaStrategy(seed=11))
        ag3 = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), min_history=16, seed=13, learning_core=core)
        rng = np.random.default_rng(11)
        for _ in range(24):
            x = rng.uniform(-1.0, 1.0, size=2)
            ag3.settle(ag3.predict(x), float(2.0 * x[0]), allow_edits=False)

        ctx_a = np.array([1.0, 0.11, 0.11, 0.11, 0.11, 0.11], dtype=np.float64)
        ctx_b = np.array([1.0, 0.89, 0.89, 0.89, 0.89, 0.89], dtype=np.float64)

        updates: list[tuple[str, np.ndarray, float]] = []
        orig_update = core.strategy.update

        def _rec_update(action: str, context: np.ndarray, reward: float) -> None:
            updates.append((action, np.asarray(context, dtype=np.float64).copy(), float(reward)))
            orig_update(action, context, reward)

        core.strategy.update = _rec_update  # type: ignore[method-assign]

        ref_op = ag3.kernel.charge_cost(0.0, phase="edit", kind="compose", target="y")
        e1 = ExprNode("var", "x0")
        p1 = RuleProgram.compile(e1, scale=2.0, bias=0.0, limit=128)
        nd1 = GraphNode(
            node_id="s_ctx_1",
            target_port="y",
            program=p1,
            image=p1.tape,
            deps=("x0",),
            edit_kind="compose",
            origin_ref=ref_op,
            canonical_key="s_ctx_1",
            expr_tree=e1,
            scale=2.0,
            bias=0.0,
            status="shadow",
            created_step=ag3.kernel.step_clock,
        )
        self.assertTrue(ag3.graph.register_node(nd1))
        ag3.editor.pending_entity_contexts["s_ctx_1"] = ctx_a.copy()

        for _ in range(4):
            x = rng.uniform(-1.0, 1.0, size=2)
            ag3.settle(ag3.predict(x), float(2.0 * x[0]), allow_edits=False)

        ref_op2 = ag3.kernel.charge_cost(0.0, phase="edit", kind="compose", target="y")
        e2 = ExprNode("var", "x1")
        p2 = RuleProgram.compile(e2, scale=0.0, bias=0.0, limit=128)
        nd2 = GraphNode(
            node_id="s_ctx_2",
            target_port="y",
            program=p2,
            image=p2.tape,
            deps=("x1",),
            edit_kind="compose",
            origin_ref=ref_op2,
            canonical_key="s_ctx_2",
            expr_tree=e2,
            scale=0.0,
            bias=0.0,
            status="shadow",
            created_step=ag3.kernel.step_clock,
        )
        self.assertTrue(ag3.graph.register_node(nd2))
        ag3.editor.pending_entity_contexts["s_ctx_2"] = ctx_b.copy()

        for _ in range(10):
            x = rng.uniform(-1.0, 1.0, size=2)
            ag3.settle(ag3.predict(x), float(2.0 * x[0]), allow_edits=False)

        self.assertGreaterEqual(len(updates), 2)
        self.assertTrue(np.allclose(updates[0][1], ctx_a), msg=f"First settled got {updates[0][1]} != {ctx_a}")
        self.assertTrue(np.allclose(updates[1][1], ctx_b), msg=f"Second settled got {updates[1][1]} != {ctx_b}")
        self.assertEqual(ag3.editor.pending_entity_contexts, {})

    def test_p0_2a_reflection_window_captures_final_step_edit_cost(self) -> None:
        ag = UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            min_history=16,
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=19),
            seed=19,
        )
        ctrl = ag.plasticity_ctrl
        assert ctrl is not None
        recorded_edit_costs: list[float] = []
        orig_rec = ctrl.meta.record_delayed_think

        def _spy_rec(int_obs, *, edit_cost: float, royalty_gain: float, is_mastered: bool = False, allow_meta_edits: bool = True, burst_key: str = "__default__") -> None:
            recorded_edit_costs.append(float(edit_cost) - ctrl.config.window_think_rent)
            orig_rec(
                int_obs,
                edit_cost=edit_cost,
                royalty_gain=royalty_gain,
                is_mastered=is_mastered,
                allow_meta_edits=allow_meta_edits,
                burst_key=burst_key,
            )

        ctrl.meta.record_delayed_think = _spy_rec  # type: ignore[method-assign]

        # Force an edit cost on the 6th step (closing step of window 0) inside maybe_edit_port
        orig_edit = ag.editor.maybe_edit_port
        step_counter = {"n": 0}

        def _edit_with_sixth_step_cost(port: str, **kwargs):
            step_counter["n"] += 1
            if step_counter["n"] == 6:
                ag.kernel.charge_cost(0.123, phase="edit", kind="compose", target=port)
            return orig_edit(port, **kwargs)

        ag.editor.maybe_edit_port = _edit_with_sixth_step_cost  # type: ignore[method-assign]
        ctrl.plasticity["y"] = 0.85

        rng = np.random.default_rng(19)
        for _ in range(6):
            x = rng.uniform(-1.0, 1.0, size=2)
            ag.settle(ag.predict(x), float(x[0] * x[1]), allow_edits=True)

        self.assertEqual(len(recorded_edit_costs), 1)
        ledger_edit = sum(
            rec.cost
            for rec in ag.kernel.ledger.records.values()
            if rec.ref.lane == "edit" and rec.target == "y"
        )
        self.assertAlmostEqual(recorded_edit_costs[0], ledger_edit, places=9)
        self.assertGreaterEqual(recorded_edit_costs[0], 0.123)

    def test_p0_2b_reflection_window_uses_window_start_obs_no_lookahead(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode

        ag2 = UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            min_history=16,
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=22),
            seed=22,
        )
        ctrl2 = ag2.plasticity_ctrl
        assert ctrl2 is not None
        ctrl2.plasticity["y"] = 0.85
        ag2.graph.port_base_err_ema["y"] = 1.0
        ag2.graph.port_err_ema["y"] = 1.0
        ctrl2.monitors["y"]._settled_errs = [1.0] * 10
        captured2: list[tuple[dict[str, float], bool]] = []
        orig_rec2 = ctrl2.meta.record_delayed_think

        def _spy_delayed2(int_obs, *, edit_cost: float, royalty_gain: float, is_mastered: bool = False, **kw) -> None:
            captured2.append((dict(int_obs), bool(is_mastered)))
            orig_rec2(int_obs, edit_cost=edit_cost, royalty_gain=royalty_gain, is_mastered=is_mastered, **kw)

        ctrl2.meta.record_delayed_think = _spy_delayed2  # type: ignore[method-assign]

        ag2.settle(ag2.predict(np.array([1.0, 0.5])), 2.0, allow_edits=True)
        expected_err_ratio = ctrl2._win_obs["y"]["int_err_ratio"]
        ref_op2 = ag2.kernel.ledger.record(1, "edit", "compose", target="y", status="promoted")
        e_mc = ExprNode("var", "x0")
        p_mc = RuleProgram.compile(e_mc, scale=2.0, bias=0.0, limit=128)
        ag2.graph.register_node(
            GraphNode(
                node_id="mid_conv2",
                target_port="y",
                program=p_mc,
                image=p_mc.tape,
                deps=("x0",),
                edit_kind="compose",
                origin_ref=ref_op2,
                canonical_key="mid_conv2",
                expr_tree=e_mc,
                scale=2.0,
                bias=0.0,
                status="consolidated",
                created_step=1,
            )
        )
        ctrl2._credited_nids.add("mid_conv2")
        ctrl2.monitors["y"]._settled_errs = [0.01] * 20
        ag2.graph.port_err_ema["y"] = 0.01
        ag2.kernel.charge_cost(0.05, phase="edit", kind="compose", target="y")
        for _ in range(5):
            ag2.settle(ag2.predict(np.array([1.0, 0.5])), 2.0, allow_edits=True)

        self.assertEqual(len(captured2), 1)
        obs_used, is_mast_used = captured2[0]
        self.assertAlmostEqual(obs_used["int_err_ratio"], expected_err_ratio, places=6)
        self.assertGreater(obs_used["int_err_ratio"], 0.5)
        self.assertFalse(is_mast_used)

    def test_p1_1_motif_chunks_enter_activity_seeds_in_high_dim(self) -> None:
        from core.self_growing.v4.activity import ActivityConfig, ActivityField

        bank = LiftedMotifBank(max_motifs=16)
        proven = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        mids = bank.harvest_from_expr(proven)
        self.assertGreaterEqual(len(mids), 1)
        core = LearningCore(motifs=bank)
        ag = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=20,
            activity_config=ActivityConfig(trial_budget=24, rounds=1),
            seed=31,
            learning_core=core,
        )
        field = ag.activity
        assert field is not None
        rng = np.random.default_rng(31)
        for _ in range(52):
            z = rng.uniform(-1.3, 1.3, size=8)
            y = float(2.0 * abs(z[5] - z[2]) * z[7])
            ag.settle(ag.predict(z), y, allow_edits=False)

        captured_seeds: list[set[str]] = []
        captured_len: list[int] = []
        orig_expand = field.expand

        def _spy_expand(port, seeds, mat, target, residual, evaluate, kernel):
            captured_len.append(len(seeds))
            captured_seeds.append({e.format() for e in seeds})
            return orig_expand(port, seeds, mat, target, residual, evaluate, kernel)

        field.expand = _spy_expand  # type: ignore[method-assign]
        ag.editor._edit_compose("y")
        self.assertGreaterEqual(len(captured_seeds), 1)
        self.assertGreater(captured_len[0], 32)
        chunk_strs = {e.format() for e, _, _ in ag.editor._last_motif_seeds}
        self.assertTrue(len(chunk_strs & captured_seeds[0]) >= 1, msg=f"chunks={chunk_strs}, seeds={len(captured_seeds[0])}")

    def test_p1_2a_and_b_fast_path_single_holdout_and_strict_motif_budget_billing(self) -> None:
        bank = LiftedMotifBank(max_motifs=16)
        proven = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        mid = bank.harvest_from_expr(proven)[0]
        for _ in range(3):
            bank.record_outcome(mid, True, 0.45)

        core = LearningCore(motifs=bank)
        ag = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=20,
            seed=41,
            learning_core=core,
        )
        rng = np.random.default_rng(41)
        # Train frames follow exact consolidated motif 2*abs(z5-z2); validation frames diverge sharply
        # while z0 matches validation only, so a fall-through search would leak/peek holdout!
        for t in range(45):
            z = rng.uniform(-1.3, 1.3, size=8)
            y = float(2.0 * abs(z[5] - z[2])) if t < 31 else float(5.0 * z[0])
            ag.settle(ag.predict(z), y, allow_edits=False)

        # Verify strict budget enforcement in _try_lifted_motifs
        mat_dummy = {f"z{i}": rng.uniform(-1.0, 1.0, size=20) for i in range(8)}
        _, _, used_trials, _ = ag.editor._try_lifted_motifs(
            mat_dummy, rng.uniform(-1.0, 1.0, size=20), [f"z{i}" for i in range(8)], max_total_trials=7
        )
        self.assertLessEqual(used_trials, 7)

        reg_calls: list[int] = []
        orig_reg = ag.editor._register_stateless_candidate

        def _spy_reg(*args, **kwargs):
            reg_calls.append(int(kwargs.get("trials_used", 0)))
            return orig_reg(*args, **kwargs)

        ag.editor._register_stateless_candidate = _spy_reg  # type: ignore[method-assign]
        cost_before = ag.kernel.total_cost_spent
        out = ag.editor._edit_compose("y")
        self.assertIsNone(out)
        self.assertEqual(len(reg_calls), 1, msg=f"Fast-path failure must not peek holdout twice: {reg_calls}")
        self.assertGreater(reg_calls[0], 0)
        self.assertGreater(ag.kernel.total_cost_spent, cost_before)

    def test_p1_2c_legacy_linear_strategy_checkpoint_raises(self) -> None:
        with self.assertRaises(ValueError):
            ContextualMetaStrategy.from_dict(
                {
                    "pulls": {"compose": 5},
                    "wins": {"compose": 2},
                    "weights": {"compose": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                }
            )

    def test_meta_quadrant_and_pos_tail_wake(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode
        from core.self_growing.v4.metacontrol import INTERNAL_FEATURE_NAMES, MetaControlAgent, MetaControlConfig, _classify_meta_quadrant

        obs_tail = {
            "int_err_ratio": 0.45,
            "int_tail_err": 1.80,
            "int_fail_streak": 0.25,
            "int_acc_rate": 0.55,
            "int_conf_gap": 1.60,
        }
        self.assertEqual(_classify_meta_quadrant(obs_tail, 1.5), "pos_tail")

        obs_noise_tail = {
            "int_err_ratio": 0.10,
            "int_tail_err": 1.50,
            "int_fail_streak": 1.00,
            "int_acc_rate": 0.20,
            "int_conf_gap": 1.40,
        }
        self.assertEqual(_classify_meta_quadrant(obs_noise_tail, -0.5), "neg_noise")

        meta = MetaControlAgent(MetaControlConfig(steady_state_gate=True, steady_sign_acc=0.50, seed=5))
        meta.pos_count = 10
        meta.neg_count = 10
        meta._meta_sign_hits = [1.0] * 12
        ref_op = meta.meta_agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target="meta_voc")
        e_neg = ExprNode("call", "add", (ExprNode("var", "int_acc_rate"), ExprNode("const", -0.2)))
        p_neg = RuleProgram.compile(e_neg, scale=-5.0, bias=0.0, limit=64)
        cons_nd = GraphNode(
            node_id="m_cons_0",
            target_port="meta_voc",
            program=p_neg,
            image=p_neg.tape,
            deps=("int_acc_rate",),
            edit_kind="compose",
            origin_ref=ref_op,
            canonical_key="m_cons_0",
            expr_tree=e_neg,
            scale=-5.0,
            bias=0.0,
            status="consolidated",
            created_step=0,
        )
        self.assertTrue(meta.meta_agent.graph.register_node(cons_nd))

        full_tail_obs = {k: 0.0 for k in INTERNAL_FEATURE_NAMES}
        full_tail_obs.update(obs_tail)
        fr = meta.meta_agent.predict(full_tail_obs)
        self.assertLessEqual(float(fr.formal_preds["meta_voc"]), 0.0)
        woken_before = meta.meta_edits_woken
        suppressed_before = meta.meta_edits_suppressed
        meta.settle_decision(fr, did_think=True, realized_voc=2.0, allow_meta_edits=True)
        self.assertEqual(meta.meta_edits_woken, woken_before + 1)
        self.assertEqual(meta.meta_edits_suppressed, suppressed_before)

    def test_contextual_meta_strategy_isolates_action_ports(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.graph import GraphNode

        strat = ContextualMetaStrategy(seed=17)
        self.assertTrue(strat.strategy_agent.editor.isolate_target_ports)
        ref_op = strat.strategy_agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target="branch")
        e_br = ExprNode("var", "err_ratio")
        p_br = RuleProgram.compile(e_br, scale=2.0, bias=0.0, limit=64)
        br_node = GraphNode(
            node_id="br_node_0",
            target_port="branch",
            program=p_br,
            image=p_br.tape,
            deps=("err_ratio",),
            edit_kind="compose",
            origin_ref=ref_op,
            canonical_key="br_node_0",
            expr_tree=e_br,
            scale=2.0,
            bias=0.0,
            status="consolidated",
            created_step=0,
        )
        self.assertTrue(strat.strategy_agent.graph.register_node(br_node))

        allowed_compose = strat.strategy_agent.editor._allowed_sources("compose", exclude_same_port=True)
        self.assertEqual(set(allowed_compose), set(EDIT_CONTEXT_NAMES))
        self.assertNotIn("br_node_0", allowed_compose)

        allowed_tune = strat.strategy_agent.editor._allowed_sources("tune", exclude_same_port=True)
        self.assertEqual(set(allowed_tune), set(EDIT_CONTEXT_NAMES))
        self.assertNotIn("br_node_0", allowed_tune)

    def test_recursive_motif_chunk_receives_f3_credit_and_rejected_motif_not_pruned(self) -> None:
        from core.self_growing.program import RuleProgram
        from core.self_growing.v4.activity import ActivityConfig
        from core.self_growing.v4.edits import _matching_chunk_motifs
        from core.self_growing.v4.graph import GraphNode

        bank = LiftedMotifBank(max_motifs=16)
        proven = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),))
        chunk_mid = bank.harvest_from_expr(proven)[0]
        chunk_expr = ExprNode("call", "abs", (ExprNode("call", "sub", (ExprNode("var", "z5"), ExprNode("var", "z2"))),))
        outer_expr = ExprNode("call", "mul", (chunk_expr, ExprNode("var", "z7")))
        matched = _matching_chunk_motifs(
            outer_expr,
            [(chunk_expr, np.ones(4, dtype=np.float64), chunk_mid)],
        )
        self.assertEqual(matched, (chunk_mid,))
        # Direct motif should not be double-credited as a chunk
        self.assertEqual(
            _matching_chunk_motifs(
                outer_expr,
                [(chunk_expr, np.ones(4, dtype=np.float64), chunk_mid)],
                exclude_mid=chunk_mid,
            ),
            (),
        )

        # Verify promoted chunk credit + rejected motif not pruned prematurely by settle()
        core = LearningCore(motifs=bank)
        ag = UnifiedSelfGrowingAgent(
            [f"z{i}" for i in range(8)],
            ("y",),
            min_history=16,
            activity_config=ActivityConfig(trial_budget=24, rounds=1),
            seed=61,
            learning_core=core,
        )
        rng = np.random.default_rng(61)
        for _ in range(24):
            z = rng.uniform(-1.3, 1.3, size=8)
            ag.settle(ag.predict(z), float(2.0 * abs(z[5] - z[2]) * z[7]), allow_edits=False)

        ref_ok = ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target="y")
        p_ok = RuleProgram.compile(outer_expr, scale=2.0, bias=0.0, limit=128)
        nd_ok = GraphNode(
            node_id="s_chunk_win",
            target_port="y",
            program=p_ok,
            image=p_ok.tape,
            deps=("z2", "z5", "z7"),
            edit_kind="compose",
            origin_ref=ref_ok,
            canonical_key="s_chunk_win",
            expr_tree=outer_expr,
            scale=2.0,
            bias=0.0,
            status="shadow",
            created_step=ag.kernel.step_clock,
        )
        self.assertTrue(ag.graph.register_node(nd_ok))
        ag.editor.pending_chunk_motifs["s_chunk_win"] = (chunk_mid,)

        ref_bad = ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target="y")
        e_bad = ExprNode("var", "z0")
        p_bad = RuleProgram.compile(e_bad, scale=0.0, bias=0.0, limit=64)
        nd_bad = GraphNode(
            node_id="s_motif_lose",
            target_port="y",
            program=p_bad,
            image=p_bad.tape,
            deps=("z0",),
            edit_kind="compose",
            origin_ref=ref_bad,
            canonical_key="s_motif_lose",
            expr_tree=e_bad,
            scale=0.0,
            bias=0.0,
            status="shadow",
            created_step=ag.kernel.step_clock,
        )
        self.assertTrue(ag.graph.register_node(nd_bad))
        other_mid = bank.harvest_from_expr(ExprNode("call", "sq", (ExprNode("call", "sub", (ExprNode("var", "x0"), ExprNode("var", "x1"))),)))[0]
        ag.editor.pending_motifs["s_motif_lose"] = other_mid

        for _ in range(10):
            z = rng.uniform(-1.3, 1.3, size=8)
            ag.settle(ag.predict(z), float(2.0 * abs(z[5] - z[2]) * z[7]), allow_edits=False)

        self.assertEqual(bank.motifs[chunk_mid].uses, 1)
        self.assertEqual(bank.motifs[chunk_mid].wins, 1)
        self.assertGreater(bank.motifs[chunk_mid].net_gain, 0.0)
        self.assertEqual(bank.motifs[other_mid].uses, 1)
        self.assertEqual(bank.motifs[other_mid].wins, 0)
        self.assertEqual(ag.editor.pending_chunk_motifs, {})
        self.assertEqual(ag.editor.pending_motifs, {})


if __name__ == "__main__":
    unittest.main()
