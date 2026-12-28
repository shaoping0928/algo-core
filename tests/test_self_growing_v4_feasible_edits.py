"""Feasible cold-start edits and causal accounting for control experiments."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import ActivityConfig, PassiveConfig, UnifiedSelfGrowingAgent
from tests.test_self_growing_v4_passive import install


def sample(agent, n, port="y"):
    for i in range(n):
        x = (i % 9 - 4.) / 4.
        agent.settle(agent.predict([x, 1. - x]), {port: x * x}, allow_edits=False)


class TestFeasibleEdits(unittest.TestCase):
    def test_only_labeled_accessible_arms_are_exposed(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], ("y", "v"), memory_max_slots=0)
        ed = ag.editor
        ed.non_temporal_ports.add("y")
        sample(ag, 32, "v")
        sample(ag, 27)
        ed.control_provider = Mock(return_value={})
        rng = ag.scheduler.rng.bit_generator.state
        self.assertEqual(ed.maybe_edit_port("y", force_think=True), ("idle", None))
        self.assertEqual(ag.scheduler.rng.bit_generator.state, rng)
        ed.control_provider.assert_not_called()
        sample(ag, 1)
        self.assertEqual(ed._feasible_edits("y"), ("compose", "branch"))
        self.assertIn("wire_prev", ed._feasible_edits("v"))
        self.assertEqual(ag.scheduler.action_probs("y")["tune"], 0.)
        self.assertNotIn(("y", "tune"), ag.scheduler.arms)
        install(ag, ExprNode("call", "sq", (ExprNode("var", "x"),)))
        self.assertIn("tune", ed._feasible_edits("y"))
        ed.gate_only_inputs_by_port["y"] = ("x",)
        self.assertNotIn("tune", ed._feasible_edits("y"))
        ed.forbidden_inputs_by_port["y"] = ("x", "z")
        self.assertEqual(ed._feasible_edits("y"), ())

    def test_balanced_sign_requires_both_sides(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], memory_max_slots=0)
        ed = ag.editor
        ed.non_temporal_ports.add("y")
        ed.balanced_sign_ports.add("y")
        for _ in range(28):
            ag.settle(ag.predict([1., 1.]), 1., allow_edits=False)
        self.assertEqual(ed._feasible_edits("y"), ())
        for _ in range(4):
            ag.settle(ag.predict([1., -1.]), -1., allow_edits=False)
        self.assertEqual(ed._feasible_edits("y"), ("compose", "branch"))

    def test_provider_before_edit_attempt_after_restoration_and_explicit_override(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], memory_max_slots=0, activity_config=ActivityConfig())
        sample(ag, 48)
        ed = ag.editor
        cfg = ed.activity.config
        trace = []
        ctx = np.asarray([.2, .4])

        def control(port):
            self.assertEqual(ed.feasible_actions, ("compose", "branch", "wire_prev"))
            self.assertIs(ed.control_context["edit_context"], ctx)
            self.assertFalse(ed.control_context["deep_compose"])
            self.assertTrue(ed.bootstrap_control["deep_compose"])
            trace.append(port)
            return {"trial_budget": 5}

        ed.control_provider = control
        ed.on_proposal = lambda p, eid: trace.append((p, eid, ed.activity.config.trial_budget))
        ed.on_attempt = lambda p, a, node: trace.append((p, a, node, ed.activity.config is cfg))
        with patch.object(ed.scheduler, "choose_action", return_value="compose"):
            act, node = ed.maybe_edit_port("y", plasticity=.9, edit_context=ctx)
        self.assertIsNotNone(node)
        self.assertEqual(trace, ["y", ("y", node.node_id, 5), ("y", act, node, True)])
        with patch.object(ed.scheduler, "choose_action", return_value="branch"), patch.object(
            ed, "_edit_branch", return_value=None
        ):
            self.assertEqual(ed.maybe_edit_port("y", control={}, **ed.control_context), ("branch", None))
        self.assertEqual(len(trace), 3)

    def test_sparse_memory_once_and_only_real_edit_cost_charged(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"])
        sample(ag, 40)
        ed = ag.editor

        def charge(cost):
            ag.kernel.charge_cost(cost, phase="edit", kind="test", target="y")

        def control(port):
            charge(4.)
            return {"sparse_surprise": 1}

        ed.control_provider = control
        ed.on_attempt = Mock()
        ed.on_proposal = Mock()
        with patch.object(ed, "_edit_cultivate_memory", side_effect=lambda *a, **kw: charge(.2)) as mem, \
             patch.object(ed.scheduler, "choose_action", return_value="branch") as choose, \
             patch.object(ed, "_edit_branch", side_effect=lambda *a, **kw: charge(.1)), \
             patch.object(ed.scheduler, "update") as update:
            self.assertEqual(ed.maybe_edit_port("y", force_think=True), ("branch", None))
        mem.assert_called_once()
        self.assertNotIn("cultivate_memory", choose.call_args.kwargs["allowed_actions"])
        ed.on_proposal.assert_not_called()
        ed.on_attempt.assert_called_once_with("y", "branch", None)
        self.assertAlmostEqual(update.call_args.args[-1], -.3 * ag.kernel.config.cost_weight)
        with patch.object(ag.graph.memory, "shadow_policies", return_value={"policy": object()}):
            self.assertNotIn("cultivate_memory", ed._feasible_edits("y"))

    def test_idle_and_passive_holdout_only_do_not_invent_trials(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], memory_max_slots=0)
        ed = ag.editor
        ed.non_temporal_ports.add("y")
        sample(ag, 24)
        ag.enable_passive(PassiveConfig())
        # Only held-out responses exist. No fit-side application may be made.
        ag.graph.history[-1].responses["y"] = (ExprNode("call", "sq", (ExprNode("var", "x"),)),)
        ed.control_provider = Mock(return_value={"passive_priority": 0.})
        ed.on_attempt = Mock()
        self.assertEqual(ed.maybe_edit_port("y", force_think=True), ("idle", None))
        ed.control_provider.assert_not_called()
        ed.on_attempt.assert_not_called()
        sample(ag, 8)
        with patch.object(ed.scheduler, "choose_action", return_value="idle"):
            self.assertEqual(ed.maybe_edit_port("y"), ("idle", None))
        ed.on_attempt.assert_called_once_with("y", "idle", None)
