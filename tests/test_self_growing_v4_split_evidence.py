"""A settled conditional residual can buy an edit opportunity, never authority."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edit_fork import fork_edit
from core.self_growing.v4.edits import EditScheduler
from core.self_growing.v4.split_evidence import propose_split
from tests.test_self_growing_v4_passive import install


def stream():
    ag = UnifiedSelfGrowingAgent(["x", "gate"], ["out"], seed=3,
                                kernel_config=UnifiedKernelConfig(enable_residual_split=True))
    parent = install(ag, ExprNode("var", "x"), port="out")
    ag.editor.gate_only_inputs_by_port["out"] = ("gate",)
    rng = np.random.default_rng(21)
    for i in range(80):
        gate = float(i % 2)
        x = float(rng.normal())
        err = 6. if gate else -6.
        ag.graph.record_history(i, {"x": x, "gate": gate, parent.node_id: x},
                                {"out": x + err}, {"out": err})
    ag.kernel.step_clock = 80
    return ag, parent


class TestSplitEvidence(unittest.TestCase):
    def test_incumbent_comparison_is_an_ablation_not_an_exploration_veto(self):
        ag, parent = stream()

        def strict_hint():
            return propose_split(ag.graph.history, "out", [parent.node_id], ["gate"],
                                 config=ag.kernel.config, min_side=5, compare_formal=True)[0]

        # The parent misses by six. Another incumbent predicts the checking
        # block exactly, but the parent still has an informative split.
        for row in ag.graph.history[46:56]:
            row.residuals["out"] = 0.
        self.assertIsNotNone(ag.editor._split_evidence("out")[0])
        self.assertIsNone(strict_hint())
        for row in ag.graph.history[46:56]:
            row.residuals["out"] = -1.
        self.assertAlmostEqual(strict_hint().check_gain_lcb, 1.)
        ag.graph.history[50].residuals.clear()
        self.assertIsNone(strict_hint())
        self.assertIsNotNone(ag.editor._split_evidence("out")[0])

    def test_comparison_uses_settled_brier_not_an_absolute_error(self):
        ag, parent = stream()
        cfg = UnifiedKernelConfig(probability_ports=("out",))
        for row in ag.graph.history:
            row.node_values[parent.node_id] = .5
            y = row.node_values["gate"]
            row.targets["out"] = y
            row.residuals["out"] = .2 if y else -.2
        hint, _ = propose_split(ag.graph.history, "out", [parent.node_id], ["gate"],
                                config=cfg, min_side=5, compare_formal=True)
        self.assertAlmostEqual(hint.check_gain_lcb, .04)

    def test_wrong_hint_cannot_displace_the_original_gate(self):
        ag, _ = stream()
        ordinary = ag.editor._edit_branch("out")
        ag, _ = stream()
        hint, _ = ag.editor._split_evidence("out")
        wrong = replace(hint, threshold=.95, left_offset=999., right_offset=-999.)
        proposed = ag.editor._edit_branch("out", split_hint=wrong)
        self.assertEqual(ordinary.canonical_key, proposed.canonical_key)
        self.assertNotIn("residual_selected", ag.kernel.ledger.records[proposed.origin_ref].details)
        self.assertEqual(len(ag.graph.shadow_nodes()), 1)

    def test_preserves_the_verified_threshold_and_parent_through_promotion(self):
        ag, parent = stream()
        rng = np.random.default_rng(91)
        history = ag.graph.history
        for row in history:
            row.node_values["gate"] = float(rng.normal())
        cut = np.median([r.node_values["gate"] for r in history[:46]])
        for row in history:
            row.residuals["out"] = 6. if row.node_values["gate"] >= cut else -6.
            row.targets["out"] = row.node_values["x"] + row.residuals["out"]
        hint, _ = ag.editor._split_evidence("out")
        proposal = ag.editor._edit_branch("out", split_hint=hint)
        self.assertTrue(ag.kernel.ledger.records[proposal.origin_ref].details["residual_selected"])
        self.assertIn(parent.node_id, proposal.deps)
        self.assertEqual(proposal.expr_tree.args[0].args[1].value, cut)
        self.assertEqual(proposal.shadow_trials, 0)
        for t in range(ag.kernel.config.min_shadow_trials):
            x, gate = float(rng.normal()), float(t % 2)
            fr = ag.predict([x, gate])
            self.assertEqual(fr.chosen_nodes["out"], parent.node_id)
            rep = ag.settle(fr, x + (6. if gate >= cut else -6.), allow_edits=False)
        self.assertEqual(rep["promoted"], [proposal.node_id])

    def test_history_only_and_chronological_recheck(self):
        ag, parent = stream()
        hint, trials = ag.editor._split_evidence("out")
        self.assertEqual((hint.gate, hint.threshold), ("gate", .5))
        self.assertEqual(hint.parent, parent.node_id)
        self.assertAlmostEqual(hint.strength, 1.)
        self.assertGreater(trials, 0)
        # Poisoning all later validation labels must not change the nomination.
        for row in ag.graph.history[56:]:
            row.targets["out"] = -1000.
        self.assertEqual(ag.editor._split_evidence("out"), (hint, trials))
        # Reverse the learned relation only on the cross-check slice.
        for row in ag.graph.history[46:56]:
            row.targets["out"] -= 2 * row.residuals["out"]
        self.assertIsNone(ag.editor._split_evidence("out")[0])

    def test_only_currently_permitted_original_forecasts_can_vote(self):
        ag, parent = stream()
        ag.editor.forbidden_inputs_by_port["out"] = ("gate",)
        self.assertIsNone(ag.editor._split_evidence("out")[0])
        ag.editor.forbidden_inputs_by_port["out"] = ("x",)
        self.assertIsNone(ag.editor._split_evidence("out")[0])
        ag.editor.forbidden_inputs_by_port.clear()
        for row in ag.graph.history[:55]:
            row.node_values.pop(parent.node_id)
        self.assertIsNone(ag.editor._split_evidence("out")[0])

    def test_constant_bias_is_not_a_split_and_probability_losses_are_bounded(self):
        ag, parent = stream()
        for row in ag.graph.history:
            row.node_values[parent.node_id] = .5
            row.targets["out"] = .9
        cfg = UnifiedKernelConfig(probability_ports=("out",))

        def hint():
            return propose_split(ag.graph.history, "out", [parent.node_id], ["gate"],
                                 config=cfg, min_side=5)[0]

        self.assertIsNone(hint())
        for row in ag.graph.history:
            row.targets["out"] = row.node_values["gate"]
            row.residuals["out"] = row.targets["out"] - .5
        self.assertEqual(hint().check_gain_lcb, .25)

    def test_only_regular_draw_is_biased_and_no_evidence_is_exact_fallback(self):
        ag, _ = stream()
        hint = ag.editor._split_evidence("out")[0]
        arms = ("compose", "branch", "tune")
        scheduler = EditScheduler(eps_explore=1.)
        never = Mock(side_effect=AssertionError("attempted to modify exploration"))
        scheduler.choose_action("out", arms, split_evidence=never)
        for a in arms:
            scheduler.update("out", a, 0.)
        scheduler.choose_action("out", arms, split_evidence=never)

        def draws(**kwargs):
            s = EditScheduler(seed=42, eps_explore=0.)
            for a in arms:
                s.update("out", a, 0.)
            actions = [s.choose_action("out", arms, **kwargs) for _ in range(150)]
            self.assertEqual([v.pulls for v in s.arms.values()], [1, 1, 1])
            return actions

        base = draws()
        self.assertEqual(draws(split_evidence=lambda: None), base)
        self.assertGreater(draws(split_evidence=lambda: hint).count("branch"), base.count("branch"))

    def test_private_live_parity_and_only_one_unverified_program(self):
        ag, parent = stream()
        ag.scheduler.eps_explore = 0.
        for arm in ag.editor._feasible_edits("out"):
            ag.scheduler.update("out", arm, 2. if arm == "branch" else 0.)
        action, candidate, cost = fork_edit(ag.editor, "out", {}, {"force_think": True})
        self.assertEqual(action, "branch")
        self.assertEqual(ag.graph.shadow_nodes(), {})
        before = ag.kernel.total_cost_spent
        _, live = ag.editor.maybe_edit_port("out", control={}, force_think=True)
        self.assertEqual(candidate.canonical_key, live.canonical_key)
        self.assertAlmostEqual(ag.kernel.total_cost_spent - before, cost)
        self.assertEqual(len(ag.graph.shadow_nodes()), 1)
        self.assertEqual(live.shadow_trials, 0)
        self.assertEqual(set(ag.graph.active_nodes()), {parent.node_id})
        ledger = ag.kernel.ledger
        self.assertEqual(ledger.records[live.origin_ref].details["residual_gate"], "gate")
        evidence, = [rec for rec in ledger.records.values() if rec.kind == "residual_split"]
        self.assertTrue(evidence.details["selected"])
        self.assertGreater(evidence.cost, 0.)
