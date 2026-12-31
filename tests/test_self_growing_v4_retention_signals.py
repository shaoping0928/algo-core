"""Settled computation histories are operands of actual V4 reviews."""
import json
from unittest import TestCase

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from core.self_growing.v4.rule_experience import RULE_OBSERVATIONS
from tests.test_self_growing_v4_passive import install


def agent(*, experience=True, **config):
    return UnifiedSelfGrowingAgent(
        ["g", "x", "z"], memory_max_slots=0, enable_regulation=True,
        kernel_config=UnifiedKernelConfig(enable_rule_experience=experience, **config),
    )


def var(name):
    return ExprNode("var", name)


def snapshot(a):
    return json.loads(json.dumps(_enc_streaming_agent(a), allow_nan=False))


class TestRetentionSignals(TestCase):
    def test_realized_dependency_and_consumer_loss_are_lagged(self):
        a = agent()
        source = install(a, var("x"))
        add = ExprNode("call", "add", (var(source.node_id), var("z")))
        child = install(a, ExprNode("call", "select", (var("g"), add, var("z"))))
        # Both branches execute. The unselected add does not feed the output.
        first = a.predict([0., 2., 5.])
        self.assertEqual(first.review.forecast.node_values["active_runs"], 0.)
        a.settle(first, 5., allow_edits=False)
        second = a.predict([1., 2., 5.])
        self.assertEqual(second.chosen_nodes["y"], child.node_id)
        row = second.review.forecast.node_values
        self.assertEqual((row["rule_deps"], row["reached_deps"], row["distinct_paths"]), (3, 2, 1))
        a.settle(second, 7., allow_edits=False)
        third = a.predict([0., 2., 5.])
        self.assertEqual(third.review.entity, source.node_id)
        row = third.review.forecast.node_values
        self.assertEqual((row["active_runs"], row["output_runs"]), (2, 1))
        self.assertEqual((row["consumer_uses"], row["consumer_gain"]), (1, 5))
        a.settle(third, 5., allow_edits=False)
        row = a.preview([0., 2., 5.]).review.forecast.node_values
        self.assertEqual((row["path_runs"], row["distinct_paths"]), (3, 2))
        self.assertAlmostEqual(row["reached_deps"], 7 / 3)
        self.assertEqual(a.kernel.regulation.model.graph.history[-1].node_values["consumer_gain"], 5.)

    def test_shadow_promotion_and_reissued_identity(self):
        a = agent(min_shadow_trials=2, consolidate_min_uses=2)
        node = install(a, var("x"), status="shadow")
        for i in range(4):
            x = (-1.) ** i
            a.settle(a.predict([0., x, 0.]), x, allow_edits=False)
        self.assertEqual(node.status, "consolidated")
        row = a.preview([0., 1., 0.]).review.forecast.node_values
        self.assertEqual((row["shadow_runs"], row["shadow_gain"]), (2, 1.5))
        self.assertEqual((row["active_runs"], row["output_runs"], row["path_runs"]), (2, 2, 2))
        old_key = node.canonical_key
        pending = a.kernel.defer(a.predict([0., 1., 0.]))
        node.canonical_key += "/reissued"
        row = a.preview([0., 1., 0.]).review.forecast.node_values
        self.assertEqual((row["shadow_runs"], row["active_runs"], row["path_runs"]), (0, 0, 0))
        a.settle(a.kernel.resume_delayed(pending), 10., allow_edits=False)
        self.assertTrue(a.graph.history[-1].rules[0].historical_only)
        node.canonical_key = old_key
        self.assertEqual(a.preview([0., 1., 0.]).review.forecast.node_values["active_runs"], 2.)

    def test_new_operand_earns_authority_only_through_future_validation(self):
        a = agent()
        node = install(a, var("x"))
        policy = a.kernel.regulation
        # Give the internal graph a program, never a vote or verification score.
        program = install(policy.model, var("active_gain"), port="reuse")
        for i, expected in enumerate((0., 1., 1.5, 1.5, 1.5)):
            if i == 2:
                node.status = "dormant"
                a.graph.invalidate_topo()
            x = (-1.) ** i
            frozen = a.predict([0., x, 0.])
            review = frozen.review
            self.assertEqual(review.forecast.formal_preds["reuse"], expected)
            # Recall needs separate evidence. Its private reads do not
            # inflate the rule's active observations before reactivation.
            self.assertIs(review.vote, True if i >= 3 else None)
            self.assertEqual(frozen.chosen_nodes["y"], None if i in (2, 3) else node.node_id)
            a.settle(frozen, x, allow_edits=False)
            frame = policy.model.graph.history[-1]
            self.assertEqual(frame.node_values["active_gain"], expected)
            self.assertAlmostEqual(frame.targets["reuse"],
                                   abs(x - review.reference) - a.kernel.config.cost_weight * review.cost)
        self.assertGreater(policy.verified[program.node_id, "retain"], 0.)
        self.assertEqual(policy.counts["learned_retain"], 1)
        self.assertEqual(policy.counts["woken"], 1)

    def test_preview_and_deferred_review_resume_the_original_readings(self):
        a = agent()
        install(a, var("x"))
        a.settle(a.predict([0., 1., 0.]), 1., allow_edits=False)
        before = snapshot(a)
        a.preview([0., 2., 0.])
        self.assertEqual(snapshot(a), before)
        key = a.kernel.defer(a.predict([0., 2., 0.]))
        b = _dec_streaming_agent(snapshot(a))
        for stream in (a, b):
            stream.settle(stream.predict([0., 3., 0.]), 3., allow_edits=False)
            resumed = stream.kernel.resume_delayed(key)
            self.assertEqual(resumed.review.forecast.node_values["active_runs"], 1.)
            stream.settle(resumed, 2., allow_edits=False)
            self.assertEqual(stream.preview([0., 4., 0.]).review.forecast.node_values["active_runs"], 3.)
        self.assertEqual(a.graph.history, b.graph.history)
        self.assertEqual(snapshot(a)["regulation"], snapshot(b)["regulation"])

    def test_disabled_and_legacy_models_keep_their_original_layout(self):
        old = agent(experience=False)
        record = snapshot(agent())
        record["regulation"]["model"] = snapshot(old)["regulation"]["model"]
        restored = _dec_streaming_agent(record)
        for stream in (old, restored):
            install(stream, var("x"))
            f = stream.predict([0., 2., 0.])
            self.assertTrue(set(RULE_OBSERVATIONS).isdisjoint(f.review.forecast.node_values))
            stream.settle(f, 2., allow_edits=False)
        self.assertTrue(restored.graph.history[-1].rules)
        self.assertEqual(old.kernel.regulation.model.graph.input_names,
                         restored.kernel.regulation.model.graph.input_names)
