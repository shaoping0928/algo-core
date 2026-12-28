"""Decision-time forecasts, observation cadence and identity-scoped meta credit."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    GraphNode,
    LearningCore,
    SelfPlasticityConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.checkpoint import _dec_meta_control, _enc_meta_control
from core.self_growing.v4.metacontrol import INTERNAL_FEATURE_NAMES, MetaControlAgent, MetaControlConfig


def install(agent, port, name, source, status="shadow"):
    expr = ExprNode("var", source)
    program = RuleProgram.compile(expr)
    origin = agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target=port)
    node = GraphNode(
        node_id=name, target_port=port, program=program, image=program.tape,
        deps=(source,), edit_kind="compose", origin_ref=origin, canonical_key=name,
        expr_tree=expr, status=status, created_step=agent.kernel.step_clock,
    )
    assert agent.graph.register_node(node)
    return node


class TestFeedbackClock(unittest.TestCase):
    def test_legacy_meta_input_extends_without_relabelling_history(self):
        old = _enc_meta_control(MetaControlAgent())
        old["meta_agent"]["graph"]["input_names"].remove("int_res_struct")
        restored = _dec_meta_control(old)
        self.assertEqual(restored.meta_agent.graph.input_names, INTERNAL_FEATURE_NAMES)
        install(restored.meta_agent, "meta_voc", "responsive", "int_res_struct", "consolidated")
        for value in (0.0, 1.0):
            fr = restored.meta_agent.preview({"int_res_struct": value})
            self.assertEqual(fr.formal_preds["meta_voc"], value)

    def test_monitor_sees_only_valid_labels_even_without_edits_and_during_wakeup(self):
        ag = UnifiedSelfGrowingAgent(
            ["x"], ("y", "z"), enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=3),
        )
        ctrl = ag.plasticity_ctrl
        for i in range(5):
            ag.settle(ag.predict([float(i)]), {"y": -i, "z": np.nan}, allow_edits=False)
        install(ag, "y", "sleep", "x", "dormant")
        ag.kernel.dormant_wait_steps["y"] = 4
        report = ag.settle(ag.predict([5.0]), {"y": -5.0})
        self.assertEqual(report["edits"]["y"], "wait_dormant")
        self.assertEqual(len(ctrl.monitors["y"]._settled_errs), 6)
        self.assertEqual(len(ctrl.monitors["z"]._settled_errs), 0)
        self.assertEqual(ctrl._win_steps["y"], 0)
        self.assertEqual(ag.edit_history, [])
        current = ctrl.control_state("y")
        self.assertIn("int_res_struct", current)
        current["plasticity"] = -1.0
        self.assertGreaterEqual(ctrl.control_state("y")["plasticity"], 0.0)

    def test_probe_cannot_collect_ordinary_income_or_survive_elapsed_windows(self):
        m = MetaControlAgent(MetaControlConfig(credit_window=3))
        m.start_window("y", {"int_novelty": 0.7})
        m.record_probe_pending({}, edit_cost=0.1, burst_key="y", candidate_ids=("mine",))
        for _ in range(12):
            m.record_delayed_think({}, edit_cost=0.1, royalty_gain=0.0, is_mastered=True,
                                   allow_meta_edits=False, burst_key="y")
        self.assertFalse(m._probe_bursts["y"])
        self.assertFalse(m._probe_sources)
        seen = m.record_delayed_think({}, edit_cost=0.1, royalty_gain=1.0,
                                      allow_meta_edits=False, burst_key="y")
        self.assertEqual(len(seen), 1)
        self.assertEqual(m.pos_count, 1)
        self.assertFalse(m.meta_agent.kernel._deferred)

    def test_matching_probe_receipt_survives_checkpoint_and_pays_once(self):
        m = MetaControlAgent()
        m.record_probe_pending({"int_novelty": 0.7}, edit_cost=0.1, burst_key="y", candidate_ids=("mine",))
        with self.assertRaises(ValueError):
            m.record_probe_pending({}, edit_cost=0.2, burst_key="y", candidate_ids=("mine",))
        saved = _dec_meta_control(_enc_meta_control(m))
        for meta in (m, saved):
            self.assertFalse(meta.resolve_probes("y", {"other": 10.0}, {"mine"}))
            one, = meta.record_delayed_think({}, edit_cost=0.0, royalty_gain=1.0, burst_key="y")
            self.assertAlmostEqual(one["realized_voc"], 1.0)
            only, = meta.resolve_probes("y", {"mine": 2.0, "other": 10.0}, set())
            self.assertAlmostEqual(only["realized_voc"], 2.0 - 0.1 * meta.config.cost_weight)
            self.assertEqual(meta._replay_frames[-1][0]["int_novelty"], 0.7)
            self.assertFalse(meta.resolve_probes("y", {"mine": 2.0}, set()))
            self.assertFalse(meta.meta_agent.kernel._deferred)

    def test_delayed_strategy_cannot_credit_a_rule_created_after_the_edit(self):
        ag = UnifiedSelfGrowingAgent(["x"], learning_core=LearningCore())

        def issue(port, *, edit_context, **_):
            nd = install(ag, port, "candidate", "x")
            ag.editor.pending_entity_contexts[nd.node_id] = edit_context.copy()
            return "compose", nd

        with patch.object(ag.editor, "maybe_edit_port", side_effect=issue):
            ag.settle(ag.predict([0.0]), 0.0)
        self.assertIn("candidate", ag.editor.pending_strategy_receipts)
        strategy = ag.learning_core.strategy
        install(strategy.strategy_agent, "compose", "late", "bias")
        self.assertFalse(ag.learning_core.clone().strategy.strategy_agent.kernel._deferred)
        with tempfile.TemporaryDirectory() as tmp:
            other = UnifiedSelfGrowingAgent.load(ag.save(Path(tmp) / "agent.json"))
        for agent in (ag, other):
            for k in range(16):
                value = float((-1) ** k)
                agent.settle(agent.predict([value]), value, allow_edits=False)
            strategy = agent.learning_core.strategy
            self.assertEqual(strategy.pulls["compose"], 1)
            self.assertEqual(strategy.strategy_agent.graph.nodes["late"].shadow_trials, 0)
            self.assertFalse(agent.editor.pending_strategy_receipts)
            self.assertFalse(strategy.strategy_agent.kernel._deferred)

    def test_double_settlement_does_not_change_meta_counts(self):
        meta = MetaControlAgent()
        _, fr, _ = meta.decide({}, arm="always_think")
        meta.settle_decision(fr, did_think=True, realized_voc=1.0)
        with self.assertRaises(RuntimeError):
            meta.settle_decision(fr, did_think=True, realized_voc=1.0)
        self.assertEqual((meta.settled_count, meta.pos_count), (1, 1))

    def test_abstention_is_not_a_negative_decision_and_outcomes_bound_forecasts(self):
        meta = MetaControlAgent(MetaControlConfig(decision_target=True, probe_eps=0.0))
        nd = install(meta.meta_agent, "meta_voc", "rule", "int_fail_streak", "consolidated")
        self.assertEqual(meta.start_window("y", {"int_fail_streak": 4.0}), 1.0)
        self.assertEqual(meta.decision_rule("y"), nd.node_id)
        nd.selection_losses[:] = [(1.0, 0.0)] * 16
        meta.meta_agent.graph.port_mean["meta_voc"] = -0.8
        self.assertEqual(meta.start_window("y", {"int_fail_streak": 4.0}), -0.8)
        self.assertIsNone(meta.decision_rule("y"))
        _, fr, choice = meta.decide({}, training=False)
        self.assertEqual(choice, "no_meta_rule")
        meta.settle_decision(fr, did_think=False, realized_voc=None)

    def test_new_probe_cannot_claim_an_older_shadow(self):
        ag = UnifiedSelfGrowingAgent(
            ["x"], enable_self_meta=True, plasticity_config=SelfPlasticityConfig(window_steps=1),
        )
        ctrl = ag.plasticity_ctrl
        install(ag, "y", "older", "x")
        ctrl._win_is_probe["y"] = True
        ctrl.plasticity["y"] = 0.75

        def unrelated(port, **_):
            ag.kernel.charge_cost(0.1, phase="edit", kind="compose", target=port)
            return "compose", None

        with patch.object(ag.editor, "maybe_edit_port", side_effect=unrelated):
            ag.settle(ag.predict([1.0]), 1.0)
        self.assertEqual(ctrl.skipped_confirmed_probes, 1)
        self.assertFalse(ctrl.meta._probe_bursts.get("y"))
