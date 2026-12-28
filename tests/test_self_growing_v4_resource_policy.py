"""Research resources follow measured long-term credit of real edits only."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.self_growing.operators import ExprNode
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.edit_fork import _fork
from core.self_growing.v4.kernel import UnifiedKernelConfig
from core.self_growing.v4.origin_credit import _version
from core.self_growing.v4.resource_policy import ResourcePolicy
from tests.test_self_growing_v4_passive import install


def effect(node, step, ref=3., loss=1., share=1., port="y"):
    return SimpleNamespace(node=node.node_id, version=tuple(_version(node)), port=port,
                           step=step, role="direct" if share == 1. else "upstream",
                           reference_loss=ref, loss=loss, gain=(ref - loss) * share, share=share)


class TestResourcePolicy(unittest.TestCase):
    def setUp(self):
        self.a = UnifiedSelfGrowingAgent(["x", "z"], memory_max_slots=0,
                                         kernel_config=UnifiedKernelConfig(enable_resource_feedback=True))
        self.policy = self.a.scheduler.resources = ResourcePolicy(5)
        self.node = install(self.a, ExprNode("var", "x"))

    def test_one_discovery_keeps_one_vote_with_signed_delayed_correction(self):
        p, n = self.policy, self.node
        p.attempted("y", "compose", n, .25)
        p.attempted("y", "compose", n, .25)
        self.assertEqual(p.preference("y", ["compose"]), [0.])
        self.assertEqual(p.summary()["cost"], .25)
        for step in range(3):
            evidence = effect(n, step, share=.5)
            salience = p.observe(self.a.graph, [evidence, evidence])
            self.assertEqual(salience, {n.node_id: .25})
            self.assertEqual(p.preference("y", ["compose", "branch"]), [.125, 0.])
            self.assertEqual(p.preference("other", ["compose"]), [0.])
        self.assertEqual(p.summary()["discoveries"], 1)
        self.assertEqual(p.summary()["observations"], 3)
        self.assertEqual(p.observe(self.a.graph, [effect(n, 4, 1., 7.)]), {})
        self.assertLess(p.preference("y", ["compose"])[0], 0.)

    def test_claims_do_not_cross_versions_or_consume_missing_labels(self):
        p, n = self.policy, self.node
        p.attempted("y", "compose", n, .25)
        stale = effect(n, 0)
        n.created_step += 1
        p.attempted("y", "branch", n, .01)
        self.assertEqual(p.observe(self.a.graph, [stale]), {})
        self.assertEqual(p.summary()["unobserved"], 1)
        self.assertFalse(p.history)
        p.observe(self.a.graph, [effect(n, 2)])
        n.status = "dormant"
        self.assertEqual(p.observe(self.a.graph, ()), {})
        n.status = "consolidated"
        value = p.observe(self.a.graph, [effect(n, 3)])
        self.assertEqual(value, {n.node_id: .5})
        self.assertEqual(p.summary()["discoveries"], 1)
        del self.a.graph.nodes[n.node_id]
        p.observe(self.a.graph, ())
        self.assertEqual(p.preference("y", ["compose", "branch"]), [0., .25])
        self.assertFalse(p.live)

    def test_coverage_exploration_keeps_idle_and_memory_and_filters_unavailable(self):
        p = self.policy
        for _ in range(9):
            p.attempted("y", "compose", None, .1)
        p.attempted("y", "idle", None, .1)
        p.attempted("y", "cultivate_memory", None, .1)
        self.assertEqual(p.summary()["attempts"], 9)
        self.assertEqual(p.summary()["empty"], 9)
        self.assertEqual(len(p.history["y"]), 5)
        weights = p.exploration("y", ["idle", "compose", "branch", "cultivate_memory"])
        self.assertEqual((weights[0], weights[-1]), (.25, .25))
        self.assertGreater(weights[2], weights[1])
        self.assertGreater(weights[1], 0.)
        self.assertAlmostEqual(sum(weights), 1.)
        self.assertIsNone(p.exploration("y", ["idle", "compose"]))
        self.assertIsNone(p.exploration("new", ["compose", "branch"]))

    def test_scheduler_and_fork_read_same_preferences_only_live_charges(self):
        p, sched = self.policy, self.a.scheduler
        actions = ["compose", "branch"]
        for k in actions:
            sched.update("y", k, 0.)
        sched.eps_explore = 0.
        p.attempted("y", "compose", self.node, .05)
        p.observe(self.a.graph, [effect(self.node, 0, loss=0.)])
        with patch.object(sched, "feasible_edits", return_value=tuple(actions)):
            probs = sched.action_probs("y", actions)
        self.assertGreater(probs["compose"], probs["branch"])
        before = p.export()
        clone = _fork(self.a.editor, "y").scheduler
        clone.resources.attempted("y", "branch", None, 1.)
        clone.resources.observe(self.a.graph, [effect(self.node, 1)])
        sampled = [clone.choose_action("y", actions) for _ in range(100)]
        self.assertEqual(before, p.export())
        self.assertEqual(sampled, [sched.choose_action("y", actions) for _ in range(100)])
        self.assertEqual(p.summary()["adjusted_draws"], 100)
        sched.eps_explore = 1.
        clone = _fork(self.a.editor, "y").scheduler
        clone.resources = None
        clone.choose_action("y", actions)
        sched.choose_action("y", actions)
        self.assertEqual(p.summary()["weighted_exploration"], 1)
        self.assertEqual(sched.rng.bit_generator.state, clone.rng.bit_generator.state)

    def test_real_editor_registers_issued_empty_and_never_idle(self):
        a, p = self.a, self.policy
        for i in range(a.editor.min_history):
            a.settle(a.predict([float(i), 0.]), i, allow_edits=False)
        with patch.object(a.editor, "_feasible_edits", return_value=("compose",)), \
                patch.object(a.scheduler, "choose_action", side_effect=("compose", "compose", "idle")), \
                patch.object(a.editor, "_edit_compose", side_effect=(self.node, None)):
            for _ in range(3):
                a.editor.maybe_edit_port("y", force_think=True)
        self.assertEqual(p.summary()["attempts"], 2)
        self.assertEqual(p.summary()["empty"], 1)
        self.assertEqual(p.summary()["tracked"], 1)
        p.observe(a.graph, [effect(self.node, 50)])
        restored = ResourcePolicy(1)
        restored.restore(json.loads(json.dumps(p.export(), allow_nan=False)))
        self.assertEqual(restored.export(), p.export())
        self.assertEqual(restored.summary(), p.summary())
        restored.observe(a.graph, [effect(self.node, 55, ref=0.)])
        self.assertNotEqual(restored.export(), p.export())

    def test_actual_draw_changes_match_unbiased_clone_including_split_and_context(self):
        p, sched = self.policy, self.a.scheduler
        actions = ["compose", "branch", "idle"]
        for a in actions:
            sched.update("y", a, 0.)
        p.attempted("y", "compose", self.node, .05)
        p.observe(self.a.graph, [effect(self.node, 0, loss=0.)])
        self.assertEqual((p.summary()["preference_changes"], p.summary()["exploration_changes"]), (0, 0))
        private = _fork(self.a.editor, "y").scheduler
        control = _fork(self.a.editor, "y").scheduler
        control.resources = None
        for actor in (sched, control, private):
            actor.meta_strategy = SimpleNamespace(
                total_pulls=lambda: 10, predict_scores=lambda x, names: {"compose": .03, "branch": .01})
        def sample(actor):
            return [actor.choose_action("y", actions, context=(.5,),
                                        split_evidence=lambda: SimpleNamespace(strength=.3)) for _ in range(180)]
        for eps, name in ((0., "preference_changes"), (1., "exploration_changes")):
            sched.eps_explore = private.eps_explore = control.eps_explore = eps
            before = p.export()
            forked = sample(private)
            self.assertEqual(p.export(), before)
            live, baseline = sample(sched), sample(control)
            self.assertEqual(live, forked)
            changes = sum(a != b for a, b in zip(live, baseline))
            self.assertGreater(changes, 0)
            self.assertEqual(p.summary()[name], changes)
            self.assertEqual(sched.rng.bit_generator.state, control.rng.bit_generator.state)
