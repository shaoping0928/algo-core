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


if __name__ == "__main__":
    unittest.main()
