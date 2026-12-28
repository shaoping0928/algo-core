"""Independent checks of internal observations, causality and earned decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from tests.test_self_growing_v4_passive import install


class TestRegulation(unittest.TestCase):
    def test_sparse_study_learns_from_measured_gain_not_a_constant_scheduler_bonus(self):
        ag = UnifiedSelfGrowingAgent(["x"], enable_self_meta=True, seed=0)
        policy = ag.kernel.regulation
        changes = 0
        for i in range(90):
            # Inject a two-valued payoff, holding the scheduler signal constant.
            ag.editor.bootstrap_control = dict(focus_tail=i % 2, deep_compose=0,
                                               sparse_surprise=0, passive_priority=1,
                                               trial_budget=36)
            plan = policy.control("y")
            entity = "n" + str(i)
            policy.proposed("y", entity)
            gain = 2. * plan["focus_tail"] - 1.
            changes += int(plan["focus_tail"] != i % 2)
            policy.feedback(dict(edit_outcome_records=[(entity, "compose", "y", .05)],
                                 promoted=[entity] if gain > 0 else [],
                                 validation_gains={entity: gain}))
            for _ in range(8):
                fr = policy.model.predict(dict(cost=i+1))
                policy.model.settle(fr, {"reuse": 0.}, allow_edits=False)
        graph = policy.model.graph
        self.assertLessEqual(len(graph.history), graph.max_history)
        self.assertEqual(graph.port_count, {"reuse": 720, "study": 90})
        self.assertTrue(any("focus_tail" in n.deps for n in graph.active_nodes("study").values()))
        self.assertGreater(changes, 0)
        self.assertEqual(changes, policy.counts["learned_plan"])
        self.assertFalse(policy.pending)
        self.assertFalse(policy.model.kernel._deferred)

    def test_failing_recall_yields_the_next_review_without_inventing_a_label(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], enable_regulation=True)
        x, z = ExprNode("var", "x"), ExprNode("var", "z")
        install(ag, ExprNode("call", "div", (x, z)), status="dormant")
        good = install(ag, x)
        ag.preview([1., 0.])
        f = ag.predict([1., 0.])
        self.assertTrue(f.review_failed)
        ag.settle(f, 1., allow_edits=False)
        self.assertEqual(ag.kernel.regulation.model.kernel.step_clock, 0)
        self.assertEqual(ag.preview([1., 0.]).review.entity, good.node_id)

    def test_faulty_shadow_expires_only_on_consecutive_labeled_opportunities(self):
        ag = UnifiedSelfGrowingAgent(["x", "z"], ("u", "v"),
                                    kernel_config=UnifiedKernelConfig(min_shadow_trials=3))
        x, z = ExprNode("var", "x"), ExprNode("var", "z")
        rule = install(ag, ExprNode("call", "div", (x, z)), "u", status="shadow")
        for i in range(5):
            ag.settle(ag.predict([2., 0.]), {"v": 1.}, allow_edits=False)
        self.assertEqual(rule.faults, 0)
        for denom in (0., 0., 1., 0., 0.):
            ag.settle(ag.predict([2., denom]), {"u": 1.}, allow_edits=False)
        self.assertEqual(rule.shadow_trials, 1)
        self.assertIn(rule.node_id, ag.graph.nodes)
        rep = ag.settle(ag.predict([2., 0.]), {"u": 1.}, allow_edits=False)
        self.assertEqual(rep["rejected"], [rule.node_id])
        self.assertFalse(ag.graph.shadow_nodes("u"))
        self.assertEqual(rep["edit_outcome_records"], [])

    def test_delay_pairs_the_original_review_and_discard_releases_both(self):
        ag = UnifiedSelfGrowingAgent(["x"], memory_max_slots=0, enable_regulation=True)
        install(ag, ExprNode("var", "x"))
        key = ag.kernel.defer(ag.predict([3.]))
        ag.kernel.discard_deferred(ag.kernel.defer(ag.predict([4.])))
        with TemporaryDirectory() as d:
            ag = ag.load(ag.save(Path(d)/"delayed.json"))
        policy = ag.kernel.regulation
        for i in range(65):
            ag.settle(ag.predict([i]), i, allow_edits=False)
        resumed = ag.kernel.resume_delayed(key)
        self.assertEqual(resumed.review.forecast.node_values["prediction"], 3.)
        ag.settle(resumed, 3., allow_edits=False)
        self.assertEqual(policy.counts["retain"], 66)
        self.assertFalse(policy.model.kernel._deferred)
        self.assertFalse(policy.model.graph.nodes)

    def test_history_is_addressable_and_sparse_ports_have_independent_clocks(self):
        agent = UnifiedSelfGrowingAgent(["x"], ("u", "v"), max_history=4)
        for i in range(8):
            agent.kernel.set_event_context(signals={"cost": i})
            agent.settle(agent.predict([i]), {"u": i, **({"v": 2.*i} if i % 2 else {})}, allow_edits=False)
        tree = agent.graph.experience
        root = tree.latest("u")[-1]
        self.assertEqual((root.first, root.last, root.count), (0, 7, 8))
        self.assertEqual(root.mean["target"], 3.5)
        self.assertEqual(root.mean["signal.cost"], 3.5)
        self.assertEqual(tree.latest("v")[-1].mean["target"], 8.)
        a, b = tree.children("u", root)
        self.assertEqual((a.first, a.last, b.first, b.last), (0, 3, 4, 7))
        self.assertIsNone(agent.graph.recall_frame(a.last))
        self.assertEqual(agent.graph.recall_frame(b.last).targets["u"], 7.)
        with TemporaryDirectory() as d:
            loaded = agent.load(agent.save(Path(d)/"graph.json"))
        self.assertEqual(loaded.graph.experience.export(), tree.export())

    def test_internal_inputs_are_lagged_and_read_only_in_evaluation(self):
        agent = UnifiedSelfGrowingAgent(["x"], enable_regulation=True)
        install(agent, ExprNode("var", "x"))
        policy = agent.kernel.regulation
        agent.kernel.set_event_context(signals={"gap": 123})
        f = agent.predict([4.])
        self.assertEqual(f.review.forecast.node_values["previous_gap"], 0.)
        self.assertNotIn("gap", f.node_values)
        agent.settle(f, 4., allow_edits=False)
        self.assertEqual(len(policy.model.graph.history), 1)
        again = agent.preview([4.])
        self.assertEqual(again.review.forecast.node_values["previous_gap"], 123.)
        before = dict(policy.counts)
        f = agent.predict([4.])
        agent.advance(f, 4.)
        self.assertEqual(policy.counts, before)
        agent.predict([5.])
        agent.kernel.cancel_pending()
        self.assertEqual(agent.preview([4.]).review.forecast, again.review.forecast)
        self.assertEqual(len(policy.model.graph.history), 1)
        self.assertEqual(agent.graph.experience.counts, {"y": 1})

    def test_unverified_recall_cannot_grant_itself_authority(self):
        agent = UnifiedSelfGrowingAgent(["x"], enable_regulation=True)
        rule = install(agent, ExprNode("var", "x"), status="dormant")
        policy = agent.kernel.regulation
        # A test program predicts the gain. It has no evidence on the first step.
        program = install(policy.model, ExprNode("var", "prediction"), "reuse")
        first = agent.predict([1.])
        self.assertEqual(first.review.entity, rule.node_id)
        self.assertIsNone(first.review.vote)
        self.assertIsNone(first.chosen_nodes["y"])
        agent.settle(first, 1., allow_edits=False)
        self.assertEqual(rule.status, "dormant")
        self.assertGreater(policy.verified[program.node_id, "recall"], 0.)
        second = agent.predict([2.])
        self.assertTrue(second.review.vote)
        self.assertIsNone(second.chosen_nodes["y"])
        agent.settle(second, 2., allow_edits=False)
        self.assertEqual(rule.status, "consolidated")
        self.assertEqual(agent.preview([3.]).chosen_nodes["y"], rule.node_id)
        self.assertEqual(policy.counts["woken"], 1)

    def test_permissions_remain_binding_after_a_rule_goes_to_sleep(self):
        ag = UnifiedSelfGrowingAgent(["x"], enable_regulation=True)
        rule = install(ag, ExprNode("var", "x"))
        self.assertEqual(ag.preview([2.]).formal_preds["y"], 2.)
        ag.editor.gate_only_inputs_by_port["y"] = ("x",)
        self.assertIsNone(ag.preview([2.]).chosen_nodes["y"])
        rule.status = "dormant"
        ag.graph.invalidate_topo()
        for i in range(10):
            f = ag.predict([i])
            self.assertIsNone(f.review)
            ag.settle(f, i, allow_edits=False)
        self.assertEqual(rule.status, "dormant")

    def test_observations_induce_real_rules_and_checkpoint_retains_them(self):
        ag = UnifiedSelfGrowingAgent(["x"], enable_self_meta=True)
        for i in range(120):
            x = math.sin(i * .8)
            ag.settle(ag.predict([x]), 2*x)
        policy = ag.kernel.regulation
        self.assertTrue(policy.model.graph.active_nodes("reuse"))
        self.assertGreater(policy.counts.get("settled_plan", 0), 0)
        with TemporaryDirectory() as d:
            other = ag.load(ag.save(Path(d)/"internal.json"))
        for i in range(15):
            x = math.cos(i)
            a, b = ag.predict([x]), other.predict([x])
            self.assertEqual(a, b)
            self.assertEqual(ag.settle(a, 2*x), other.settle(b, 2*x))
        self.assertEqual(policy.last, other.kernel.regulation.last)

    def test_probability_forecasts_never_pay_for_absolute_error(self):
        ag = UnifiedSelfGrowingAgent(["x"], kernel_config=UnifiedKernelConfig(probability_ports=("y",)))
        seq = [1.] + [0.]*8
        for y in seq * 8:
            ag.settle(ag.predict([-3.]), y, allow_edits=False)
        n = install(ag, ExprNode("var","x"), status="shadow")
        for y in seq:
            f = ag.predict([-3.])
            self.assertEqual(f.shadow_preds["y"][n.node_id], 0.)
            self.assertEqual(f.node_values["x"], -3.)
            ag.settle(f, y, allow_edits=False)
        self.assertGreater(n.shadow_err_sum, n.shadow_ref_err_sum)
        self.assertFalse(n.is_active)
