"""Parent/child comparisons use only forecasts frozen on the same port and fact."""
from dataclasses import replace
import json
import unittest

from core.self_growing.v4.graph import UnifiedGraph
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from core.self_growing.v4.kernel import UnifiedKernel, UnifiedKernelConfig
from core.self_growing.v4.memory import EpisodicMemoryBank
from core.self_growing.v4.paired_readout import PairedReadout
from tests.test_self_growing_v4_origin_credit import _rule


def setup(*, parent_port="y", status="consolidated", **cfg):
    g = UnifiedGraph(("x", "z"), ("y", "aux"), memory=EpisodicMemoryBank(max_slots=0))
    k = UnifiedKernel(g, UnifiedKernelConfig(min_shadow_trials=4, demote_min_uses=200, **cfg))
    parent = _rule(k, parent_port, "x")
    child = _rule(k, "y", parent.node_id, "z", status=status)
    return k, PairedReadout(), parent.node_id, child.node_id


def observe(k, study, *, x=1., z=1., y=1.):
    fr = k.freeze(dict(x=x, z=z))
    study.on_fact(k, fr, "y", y)
    k.settle(fr, {"y": y})


class TestPairedReadout(unittest.TestCase):
    def test_out_of_range_child_keeps_running_and_can_earn_extended_support(self):
        agent = UnifiedSelfGrowingAgent(("x", "z"), memory_max_slots=0,
            kernel_config=UnifiedKernelConfig(min_shadow_trials=4, enable_paired_readout=True))
        k = agent.kernel
        parent = _rule(k, "y", "x")
        agent.settle(agent.predict([1., 0.]), 1., allow_edits=False)
        agent.settle(agent.predict([5., 0.]), 5., allow_edits=False)
        child = _rule(k, "y", parent.node_id, "z", status="provisional")
        parent.selection_losses = [(2., 20.)] * 8
        # Neither prediction has a credible paired advantage here.
        for y in (1., 2., 1., 2.):
            agent.settle(agent.predict([1., 1.]), y, allow_edits=False)
        self.assertEqual(agent.preview([1., 1.]).chosen_nodes["y"], child.node_id)
        agent = _dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(agent))))
        # A correction unseen in this pair may still be supported by the stream.
        self.assertEqual(agent.preview([1., 4.]).chosen_nodes["y"], child.node_id)
        # Merely crossing the previous maximum is not evidence of harm.
        self.assertEqual(agent.preview([1., 4.01]).chosen_nodes["y"], child.node_id)
        self.assertEqual(agent.preview([5., -4.01]).chosen_nodes["y"], child.node_id)
        self.assertEqual(agent.preview([5., -100.]).chosen_nodes["y"], parent.node_id)
        # A parent extrapolating beyond known targets cannot take over on this basis.
        self.assertEqual(agent.preview([101., -100.]).chosen_nodes["y"], child.node_id)
        frozen = agent.predict([1., 100.])
        self.assertEqual(frozen.chosen_nodes["y"], parent.node_id)
        self.assertEqual(frozen.active_preds["y"][child.node_id], 101.)
        agent.settle(frozen, 101., allow_edits=False)
        self.assertEqual(agent.preview([1., 100.]).chosen_nodes["y"], child.node_id)

    def test_prior_range_does_not_override_a_verified_child_advantage(self):
        agent = UnifiedSelfGrowingAgent(("x", "z"), memory_max_slots=0,
            kernel_config=UnifiedKernelConfig(min_shadow_trials=4, enable_paired_readout=True))
        parent = _rule(agent.kernel, "y", "x")
        for x in (0., 1.):
            agent.settle(agent.predict([x, 0.]), x, allow_edits=False)
        child = _rule(agent.kernel, "y", parent.node_id, "z", status="provisional")
        for x in (1., 2., 3., 4.):
            agent.settle(agent.predict([x, x]), 2. * x, allow_edits=False)
        # 2*x remains the same relationship. The new target lies outside
        # every historical label, and the parent lies inside that interval.
        for model in (agent, _dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(agent))))):
            self.assertEqual(model.preview([6., 6.]).chosen_nodes["y"], child.node_id)
            self.assertEqual(model.preview([6., 6.]).formal_preds["y"], 12.)

    def test_veto_cannot_delegate_to_a_higher_ranked_unrelated_rule(self):
        k, study, parent, child = setup()
        third = _rule(k, "y", "z").node_id
        for _ in range(4):
            observe(k, study)
        scores = {parent: -3., third: -2., child: -1.}
        self.assertEqual(study.select(k, "y", scores, child), parent)

    def test_live_delayed_selection_and_evaluation_keep_a_single_audit(self):
        agent = UnifiedSelfGrowingAgent(("x", "z"), memory_max_slots=0,
            kernel_config=UnifiedKernelConfig(min_shadow_trials=4, enable_paired_readout=True))
        k = agent.kernel
        parent = _rule(k, "y", "x")
        child = _rule(k, "y", parent.node_id, "z")
        # Historical data on which the child was not present distort raw rankings.
        parent.selection_losses = [(10., 20.)] * 8
        for _ in range(4):
            agent.settle(agent.predict([1., 1.]), 1., allow_edits=False)
        before = k.paired_readout.export()
        fr = agent.preview([1., 1.])
        self.assertEqual(fr.chosen_nodes["y"], parent.node_id)
        self.assertEqual(fr.readout_changes, (("y", child.node_id, parent.node_id),))
        self.assertEqual(before, k.paired_readout.export())
        ticket = k.defer(agent.predict([1., 1.]))
        saved = _dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(agent))))
        self.assertEqual(before, saved.kernel.paired_readout.export())
        resumed = saved.kernel.resume_delayed(ticket)
        self.assertEqual(resumed.readout_changes, fr.readout_changes)
        saved.settle(resumed, 1., allow_edits=False)
        report = saved.kernel.paired_readout.summary()
        self.assertEqual((report["facts"], report["changes"], report["change_gain"]), (5, 1, 1.))
        saved.kernel.paired_readout.restart(child.node_id)
        self.assertEqual(saved.kernel.paired_readout.summary()["pairs"], 0)

    def test_audit_skips_memory_overrides_and_records_losses_too(self):
        k, study, parent, child = setup()
        fr = k.freeze(dict(x=1., z=1.))
        fr = replace(fr, readout_changes=(("y", child, parent),))
        study.on_fact(k, replace(fr, chosen_memory_hits={"y": object()}), "y", 2.)
        self.assertEqual(study.summary()["changes"], 0)
        k.cancel_pending()
        k.step_clock += 1
        fr = replace(k.freeze(dict(x=1., z=1.)), readout_changes=(("y", child, parent),))
        study.on_fact(k, fr, "y", 2.)
        self.assertEqual(study.summary()["change_gain"], -1.)
        self.assertEqual(study.summary()["changes"], 1)

    def test_only_paired_harm_vetoes_and_never_mutates_an_unselected_program(self):
        k, study, parent, child = setup()
        scores = {parent: -2., child: -1.}
        for _ in range(3):
            observe(k, study)
        self.assertEqual(study.select(k, "y", scores, child), child)
        observe(k, study)
        before = study.export()
        self.assertEqual(study.summary()["blocked"], 1)
        self.assertEqual(study.select(k, "y", scores, child), parent)
        self.assertEqual(study.select(k, "y", {child: -1.}, child), child)
        self.assertEqual(study.select(k, "y", scores, None), None)
        self.assertEqual(study.export(), before)
        # A child still executes on every frame, and can regain authority.
        for _ in range(65):
            observe(k, study, y=2.)
        self.assertEqual(study.summary()["comparisons"], 69)
        self.assertEqual(study.summary()["examples"]["supported"]["samples"], 64)
        self.assertEqual(study.select(k, "y", scores, child), child)

    def test_a_single_outlier_and_missing_labels_cannot_revoke_authority(self):
        k, study, parent, child = setup(cost_weight=0.)
        for z in (0., 0., 0., 5000.):
            observe(k, study, z=z)
        self.assertEqual(study.summary()["supported"], 1)
        self.assertEqual(study.summary()["blocked"], 0)
        self.assertEqual(study.select(k, "y", {parent: -2., child: -1.}, child), child)
        fr = k.freeze(dict(x=2., z=1.))
        study.on_fact(k, fr, "missing", 2.)
        study.on_fact(k, fr, "y", float("nan"))
        self.assertEqual(study.summary()["facts"], 4)
        study.on_fact(k, fr, "y", 2.)
        study.on_fact(k, fr, "y", 2.)
        self.assertEqual(study.summary()["facts"], 5)
        self.assertEqual(study.summary()["comparisons"], 5)

    def test_shadow_brier_feedback_cost_and_pruning(self):
        k, study, parent, child = setup(status="shadow", probability_ports=("y",))
        fr = k.freeze(dict(x=.5, z=.25))
        self.assertIn(child, fr.shadow_preds["y"])
        study.on_fact(k, fr, "y", 0.)
        row = study.summary()["examples"]["pending"]
        cost = fr.shadow_costs["y"][child] - fr.active_costs["y"][parent]
        self.assertAlmostEqual(row["parent_gain"], .75**2 - .5**2 + k.config.cost_weight * cost)
        del k.graph.nodes[child]
        study.prune(k.graph)
        self.assertEqual(study.summary()["pairs"], 0)

    def test_other_targets_permissions_and_expired_delayed_receipts(self):
        k, study, _, _ = setup(parent_port="aux")
        observe(k, study)
        self.assertEqual(study.summary()["pairs"], 0)
        k, study, parent, child = setup()
        k.permitted = lambda node: node.node_id != parent
        observe(k, study)
        self.assertEqual(study.summary()["pairs"], 0)
        k.permitted = lambda node: True
        ticket = k.defer(k.freeze(dict(x=2., z=1.)), port="y")
        observe(k, study)
        old = k.graph.nodes[parent]
        k.graph.nodes[parent] = replace(old, created_step=k.step_clock)
        delayed = k.resume_delayed(ticket)
        self.assertIn(child, delayed.active_preds["y"])
        self.assertNotIn(parent, delayed.active_preds["y"])
        study.on_fact(k, delayed, "y", 2.)
        self.assertEqual(study.summary()["comparisons"], 1)
        study.prune(k.graph)
        self.assertEqual(study.summary()["pairs"], 0)

    def test_json_restart_does_not_reuse_a_fact_or_a_replaced_version(self):
        k, study, parent, child = setup()
        for _ in range(4):
            observe(k, study)
        restored = PairedReadout()
        restored.restore(json.loads(json.dumps(study.export(), allow_nan=False)))
        self.assertEqual(restored.export(), study.export())
        scores = {parent: -2., child: -1.}
        self.assertEqual(restored.select(k, "y", scores, child), parent)
        node = k.graph.nodes[child]
        k.graph.nodes[child] = replace(node, origin_ref=k.charge_cost(0., phase="edit", kind="replace"))
        self.assertEqual(restored.select(k, "y", scores, child), child)
        observe(k, restored)
        self.assertEqual(restored.summary()["supported"], 0)
        self.assertEqual(restored.summary()["examples"]["pending"]["samples"], 1)
