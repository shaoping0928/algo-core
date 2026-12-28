"""Live evidence must be conditional, conserved, and known before the label."""
import json
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.contribution import retained_advantage
from core.self_growing.v4.kernel import UnifiedKernelConfig
from tests.test_self_growing_v4_origin_credit import _memory
from tests.test_self_growing_v4_passive import install
from tests.test_self_growing_v4_rule_experience import restore, switch, var


def make(ports=("y",), memory=0, **cfg):
    return UnifiedSelfGrowingAgent(["g", "x", "z"], ports, memory_max_slots=memory,
        kernel_config=UnifiedKernelConfig(enable_path_credit=True, **cfg),
        enable_origin_credit=True, seed=36)


def register(a, *nodes):
    for node in nodes:
        a.kernel.origin_credit.record_issue(node, source={"kind": "live"})


class TestContribution(unittest.TestCase):
    def test_default_never_rewards_static_sibling_even_without_research(self):
        a = UnifiedSelfGrowingAgent(["g", "x", "z"], ("left", "right", "y"),
                                    memory_max_slots=0, enable_origin_credit=True)
        left = install(a, var("x"), "left")
        right = install(a, var("z"), "right")
        root = install(a, switch("g", left.node_id, right.node_id))
        register(a, left, right, root)
        token = a.kernel.defer(a.predict([1., 2., 7.]), port="y")
        a = restore(a)
        a.settle(a.kernel.resume_delayed(token), {"y": 2.}, allow_edits=False)
        self.assertGreater(a.graph.nodes[left.node_id].royalty_gain, 0.)
        self.assertEqual(a.graph.nodes[right.node_id].royalty_gain, 0.)
        paid = a.kernel.origin_credit.summary()["last"]["recipients"]
        self.assertEqual({p["entity"] for p in paid}, {left.node_id, root.node_id})

    def test_different_port_inactive_sibling_receives_nothing(self):
        a = make(("left", "right", "y"), enable_resource_feedback=True)
        left = install(a, var("x"), "left", "provisional")
        right = install(a, var("z"), "right", "provisional")
        root = install(a, switch("g", left.node_id, right.node_id))
        register(a, left, right, root)
        for node in (left, right, root):
            a.scheduler.resources.attempted(node.target_port, node.edit_kind, node, 1.)
        f = a.predict([1., 2., 7.])
        self.assertEqual(f.formal_preds["y"], 2.)
        a.settle(f, {"y": 2.}, allow_edits=False)
        self.assertAlmostEqual(left.royalty_gain, .8)
        self.assertEqual(right.royalty_gain, 0.)
        rows = a.kernel.contribution.last
        self.assertEqual({r.node for r in rows}, {root.node_id, left.node_id})
        self.assertAlmostEqual(sum(r.gain for r in rows), 2.)
        self.assertAlmostEqual(sum(r.share for r in rows), 1.)
        self.assertEqual(set(a.scheduler.node_salience), {root.node_id, left.node_id})
        self.assertEqual(a.kernel.origin_credit.summary()["unassigned"], 0.)
        self.assertEqual(right.status, "provisional")
        with self.assertRaises(RuntimeError):
            a.settle(f, {"y": 2.})

    def test_freeze_does_not_hindsight_pick_and_loss_can_be_negative(self):
        a = make()
        x, z, g = (install(a, var(name)) for name in ("x", "z", "g"))
        register(a, x, z, g)
        x.recent_errs, z.recent_errs, g.recent_errs = [0.], [1.], [2.]
        f = a.predict([3., 2., 4.])
        self.assertEqual(f.alternatives, (("y", x.node_id, z.node_id, 4.),))
        z.recent_errs = [100.]
        a.settle(f, 3.5, allow_edits=False)
        row, = a.kernel.contribution.last
        self.assertEqual((row.loss, row.reference_loss, row.gain), (1.5, .5, -1.))
        self.assertLess(x.live_gain_sum, 0.)
        self.assertEqual(z.live_uses, 0)
        self.assertEqual(len(g.selection_losses), 1)
        self.assertEqual(a.kernel.origin_credit.summary()["net"], -1.)

    def test_only_replaceable_outputs_and_exclusive_ancestors_count(self):
        a = make(("src", "y"))
        common = install(a, var("x"), "src")
        primary = install(a, var(common.node_id))
        child = install(a, var(primary.node_id))
        fallback = install(a, ExprNode("call", "add", (var(common.node_id), var("z"))))
        primary.recent_errs, child.recent_errs, fallback.recent_errs = [0.], [1.], [2.]
        f = a.predict([0., 2., 3.])
        self.assertIn(("y", primary.node_id, fallback.node_id, 5.), f.alternatives)
        a.settle(f, {"y": 2.}, allow_edits=False)
        item, = a.kernel.contribution.last
        self.assertEqual((item.node, item.gain, common.royalty_gain), (primary.node_id, 3., 0.))

    def test_memory_override_no_graph_reward_and_residual_only_adds_increment(self):
        for kind in ("actual", "residual"):
            a = make(memory=8)
            n = install(a, var("x"))
            policy = _memory(a.kernel, kind)
            register(a, n, policy)
            f = a.predict([0., 2., 3.])
            a.settle(f, 3., allow_edits=False)
            if kind == "actual":
                self.assertEqual((n.live_uses, a.kernel.contribution.last), (0, ()))
            else:
                item, = a.kernel.contribution.last
                self.assertEqual((item.gain, n.live_uses), (2., 1))
                self.assertAlmostEqual(a.kernel.origin_credit.summary()["net"],
                                       3. - a.kernel.config.cost_weight * f.chosen_memory_hits["y"].read_cost)

    def test_default_memory_replacement_tracks_error_but_cannot_consolidate_the_rule(self):
        a = UnifiedSelfGrowingAgent(["x"], kernel_config=UnifiedKernelConfig(consolidate_min_uses=1))
        node = install(a, var("x"), status="provisional")
        _memory(a.kernel, "actual")
        f = a.predict([2.])
        self.assertEqual(f.formal_preds["y"], 3.)
        a.settle(f, 3., allow_edits=False)
        self.assertEqual(len(node.selection_losses), 1)
        self.assertEqual((node.live_uses, node.live_gain_sum, node.status), (0, 0., "provisional"))

    def test_default_consolidation_cannot_upgrade_a_losing_branch_on_deciding_frame(self):
        a = UnifiedSelfGrowingAgent(["g", "x", "z"], ("left", "right", "y"),
                                    kernel_config=UnifiedKernelConfig(consolidate_min_uses=10))
        left = install(a, var("x"), "left", "provisional")
        right = install(a, var("z"), "right", "provisional")
        root = install(a, switch("g", left.node_id, right.node_id), status="provisional")
        for i in range(9):
            target = 10. if i % 2 else -10.
            a.settle(a.predict([1., target, 4.]), {"y": target}, allow_edits=False)
        a.settle(a.predict([0., 0., 4.]), {"y": 0.}, allow_edits=False)
        self.assertEqual(root.status, "consolidated")
        self.assertEqual(right.status, "provisional")

    def test_shadow_does_not_pay_unselected_parents_on_promotion(self):
        a = make(("src", "y"), min_shadow_trials=3)
        left = install(a, var("x"), "src")
        root = install(a, switch("g", left.node_id, "z"), status="shadow")
        for target in (5., -5., 5.):
            a.settle(a.predict([0., 7., target]), {"y": target}, allow_edits=False)
        self.assertTrue(root.is_active)
        self.assertEqual(left.royalty_gain, 0.)
        self.assertEqual(a.kernel.contribution.last, ())

    def test_port_contract_and_deferred_version_isolation(self):
        a = make(probability_ports=("y",))
        n = install(a, var("x"))
        token = a.kernel.defer(a.predict([0., .25, 0.]))
        a = restore(a)
        delayed = a.kernel.resume_delayed(token)
        a.settle(delayed, 1., allow_edits=False)
        row, = a.kernel.contribution.last
        self.assertAlmostEqual(row.gain, 1. - .75 ** 2)
        token = a.kernel.defer(a.predict([0., .75, 0.]))
        a.graph.nodes[n.node_id].canonical_key += "-new"
        a.settle(a.kernel.resume_delayed(token), 1., allow_edits=False)
        self.assertFalse(a.kernel.contribution.last)

    def test_one_local_condition_can_win_without_taking_both_sides(self):
        a = make(enable_local_evidence=True, min_shadow_trials=3, demote_min_uses=50)
        general = install(a, ExprNode("const", 0.))
        specialist = install(a, switch("g", "x", "z"))
        for g in (0., 1., 0., 1., 0.):
            a.settle(a.predict([g, 1., 10.]), g, allow_edits=False)
        self.assertEqual(a.preview([1., 1., 10.]).chosen_nodes["y"], general.node_id)
        a.settle(a.predict([1., 1., 10.]), 1., allow_edits=False)
        self.assertGreater(retained_advantage(a.graph, specialist, a.kernel.config, local_only=True), 0.)
        before = json.dumps(_enc_streaming_agent(a), sort_keys=True)
        self.assertEqual(a.preview([1., 1., 10.]).chosen_nodes["y"], specialist.node_id)
        self.assertEqual(a.preview([0., 1., 10.]).chosen_nodes["y"], general.node_id)
        self.assertEqual(json.dumps(_enc_streaming_agent(a), sort_keys=True), before)
        a = restore(a)
        f = a.predict([1., 1., 10.])
        self.assertEqual(f.local_changes, (("y", general.node_id, specialist.node_id),))
        a.settle(f, 1., allow_edits=False)
        self.assertEqual(a.kernel.contribution.stats["local_gain"], 1.)
        a.graph.nodes[specialist.node_id].canonical_key += "-new"
        self.assertEqual(a.preview([1., 1., 10.]).chosen_nodes["y"], general.node_id)

    def test_globally_bad_specialist_can_recover_only_inside_its_supported_path(self):
        for general in (True, False):
            a = make(enable_local_evidence=True, demote_min_uses=60)
            if general:
                base = install(a, var("g"))
            specialist = install(a, switch("g", "x", "z"))
            for i in range(48):
                g = float(i % 4 == 0)
                a.settle(a.predict([g, 2., 99.]), 2. * g, allow_edits=False)
            old = base.node_id if general else None
            self.assertEqual(a.preview([0., 2., 99.]).chosen_nodes["y"], old)
            f = a.predict([1., 2., 99.])
            self.assertEqual(f.local_changes, (("y", old, specialist.node_id),))
            self.assertEqual(f.formal_preds["y"], 2.)
            a.settle(f, 2., allow_edits=False)
            self.assertGreater(a.kernel.contribution.stats["local_gain"], 0.)

    def test_abstention_supplies_a_baseline_for_local_retention_without_a_payment(self):
        a = make(enable_local_evidence=True, min_shadow_trials=3, demote_min_uses=60)
        node = install(a, switch("g", "x", "z"))
        for _ in range(24):
            a.settle(a.predict([0., 2., 99.]), 0., allow_edits=False)
        for _ in range(3):
            f = a.predict([1., 2., 99.])
            self.assertIsNone(f.chosen_nodes["y"])
            self.assertIn(node.node_id, f.active_preds["y"])
            a.settle(f, 2., allow_edits=False)
            self.assertFalse(a.kernel.contribution.last)
        self.assertGreater(retained_advantage(a.graph, node, a.kernel.config, local_only=True), 0.)

    def test_delayed_port_keeps_cross_port_path_and_never_redistributes_expired_share(self):
        for replaced in (False, True):
            a = make(("left", "right", "y"))
            left = install(a, var("x"), "left")
            right = install(a, var("z"), "right")
            root = install(a, switch("g", left.node_id, right.node_id))
            register(a, left, right, root)
            token = a.kernel.defer(a.predict([1., 2., 7.]), port="y")
            a = restore(a)
            left = a.graph.nodes[left.node_id]
            if replaced:
                left.canonical_key += "-new"
            a.settle(a.kernel.resume_delayed(token), {"y": 2.}, allow_edits=False)
            self.assertEqual(left.royalty_gain, 0. if replaced else .8)
            self.assertEqual(left.live_uses, 0)
            self.assertEqual(a.graph.nodes[root.node_id].live_gain_sum,
                             1.2 - a.kernel.config.cost_weight * a.graph.nodes[root.node_id].live_cost_sum)
            self.assertAlmostEqual(a.kernel.origin_credit.summary()["unassigned"], .8 if replaced else 0.)
            self.assertEqual({r.run.port for r in a.graph.history[-1].rules}, {"y"})

    def test_research_effect_is_invariant_to_units_even_for_rejection(self):
        def outcome(scale, sign):
            a = make(enable_resource_feedback=True, min_shadow_trials=3)
            node = install(a, var("x"), status="shadow")
            before = a.scheduler._get_arm("y", "compose").reward_ema
            for i in (1., -1., 1.):
                report = a.settle(a.predict([0., i * scale * sign, 0.]), i * scale, allow_edits=False)
            [(nid, _, _, reward)] = report["edit_outcome_records"]
            self.assertEqual(nid, node.node_id)
            self.assertAlmostEqual(a.scheduler.arms["y", "compose"].reward_ema,
                                   a.scheduler.decay * before
                                   + (1. - a.scheduler.decay) * reward * a.scheduler.temperature)
            return reward
        for sign in (1., -1.):
            small = outcome(1., sign)
            self.assertGreater(small * sign, 0.)
            self.assertAlmostEqual(small, outcome(100., sign))

    def test_provisional_evidence_hands_off_to_paired_window_even_for_unused_rule(self):
        a = make(min_shadow_trials=3, demote_min_uses=60)
        rule = install(a, var("x"), status="provisional")
        rule.shadow_gains[:] = [1., 1., 1.]
        a.settle(a.predict([0., 1., 0.]), 0., allow_edits=False)
        self.assertEqual(rule.live_uses, 1)
        self.assertEqual(a.kernel._counterfactual_marginal_delta(rule.node_id), 1.)
        other = install(a, var("z"))
        other.recent_errs = [0.]
        for _ in range(2):
            a.settle(a.predict([0., 1., 0.]), 0., allow_edits=False)
        self.assertEqual(rule.live_uses, 1)
        self.assertEqual(a.kernel._counterfactual_marginal_delta(rule.node_id), 0.)

    def test_full_checkpoint_round_trip_preserves_next_draw(self):
        a = make(enable_local_evidence=True, enable_resource_feedback=True)
        for i in range(54):
            a.settle(a.predict([i % 2, i % 7, i % 5]), float(i % 7 + i % 5))
        b = restore(a)
        self.assertGreater(a.scheduler.resources.summary()["attempts"], 0)
        for i in range(54, 88):
            obs = [i % 2, i % 7, i % 5]
            f, g = a.predict(obs), b.predict(obs)
            self.assertEqual(f, g)
            self.assertEqual(a.settle(f, float(sum(obs[1:]))), b.settle(g, float(sum(obs[1:]))))
        self.assertEqual(a.kernel.contribution.summary(), b.kernel.contribution.summary())
        self.assertEqual(a.scheduler.resources.export(), b.scheduler.resources.export())
