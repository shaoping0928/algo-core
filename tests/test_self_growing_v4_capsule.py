"""Native shadow packaging must preserve graph execution, faults, and accounting."""
from copy import deepcopy
import json
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.tape import Tape, instruction
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.capsule import pack_candidate
from core.self_growing.v4.checkpoint import (
    _dec_graph, _dec_streaming_agent, _enc_graph, _enc_streaming_agent,
)
from core.self_growing.v4.kernel import UnifiedKernelConfig
from core.self_growing.v4.rule_paths import execution_path
from tests.test_self_growing_v4_passive import install


def call(op, *args):
    return ExprNode("call", op, tuple(ExprNode("var", a) if isinstance(a, str)
                                    else a for a in args))


class TestCapsule(unittest.TestCase):
    def setUp(self):
        self.agent = UnifiedSelfGrowingAgent(["x", "g", "z"])
        self.graph = self.agent.graph
        self.parent = install(self.agent, call("mul", "x", "z"))
        self.parent.scale, self.parent.bias = -0.03, 1.55
        self.parent.program = RuleProgram.compile(self.parent.expr_tree, scale=-0.03, bias=1.55)
        self.parent.image = self.parent.program.tape
        self.left = install(self.agent, call("sub", self.parent.node_id, "x"))
        self.right = install(self.agent, call("add", "z", self.parent.node_id))
        self.expr = call("select", "g", self.left.node_id, self.right.node_id)
        self.candidate = install(self.agent, self.expr, status="shadow")

    def test_packed_diamond_has_one_copy_per_source_and_pays_for_all_steps(self):
        parents = (self.parent, self.left, self.right)
        before = deepcopy(parents)
        nid = self.candidate.node_id
        samples = [dict(x=x, g=g, z=4.) for x in (-3., 0., 12.6123456789) for g in (.5, 1.)]
        expected = [self.agent.preview(row).shadow_preds["y"][nid] for row in samples]
        origin = self.candidate.origin_ref
        ids = pack_candidate(self.graph, self.candidate, permitted=self.agent.kernel.permitted)
        self.assertEqual(ids, tuple(n.node_id for n in parents))
        self.assertEqual(before, parents)
        self.assertEqual(self.candidate.origin_ref, origin)
        self.assertEqual(self.candidate.deps, ("g", "x", "z"))
        self.assertIsNone(self.candidate.expr_tree)
        self.assertIn("|capsule=", self.candidate.canonical_key)
        self.assertEqual(pack_candidate(self.graph, self.candidate), ())
        split = 1 + sum(n.program.split + 4 for n in parents)
        self.assertEqual(self.candidate.program.split, split)
        for n in parents:
            n.status = "archived"
        self.graph.invalidate_topo()
        self.assertEqual(expected, [self.agent.preview(row).shadow_preds["y"][nid] for row in samples])
        g = _dec_graph(json.loads(json.dumps(_enc_graph(self.graph))))
        for row, wanted in zip(samples, expected):
            node = g.nodes[nid]
            value, run = g.evaluate_node_forward(node, row)
            self.assertEqual(value, wanted)
            self.assertEqual(run.cost, 2 * split)
            self.assertEqual(execution_path(node, row, run=run)[0], (int(row["g"] == .5),))
            self.assertEqual(node.canonical_key, self.candidate.canonical_key)

    def test_preserves_intermediate_rejection_even_on_inactive_branch(self):
        parent = install(self.agent, ExprNode("var", "x"))
        shadow = install(self.agent, call("select", "g", parent.node_id, "z"), status="shadow")
        self.assertEqual(pack_candidate(self.graph, shadow), (parent.node_id,))
        for x in (-1e9, 1e9, 1e9+1, -1e9-1):
            for g in (1., 0.):
                row = dict(x=x, g=g, z=-1.)
                actual, _ = self.graph.evaluate_node_forward(shadow, row)
                if abs(x) > 1e9:
                    self.assertIsNone(actual)
                else:
                    self.assertEqual(actual, x if g else -1.)

    def test_permissions_and_instruction_limits_never_partially_rewrite(self):
        snapshot = deepcopy(self.candidate)
        for args in (dict(max_steps=17), dict(permitted=lambda n: n is not self.left),
                     dict(permitted=lambda n: n.expr_tree is not None)):
            self.assertEqual(pack_candidate(self.graph, self.candidate, **args), ())
            self.assertEqual(snapshot, self.candidate)
        self.assertEqual(pack_candidate(self.graph, self.left), ())
        self.assertTrue(pack_candidate(self.graph, self.candidate, max_steps=18))

    def test_refuses_unavailable_stateful_cross_port_or_guarded_ancestors(self):
        expected = deepcopy(self.candidate)
        for field, value in (("status", "archived"), ("stateful", True), ("target_port", "other")):
            old = getattr(self.parent, field)
            setattr(self.parent, field, value)
            self.assertEqual(pack_candidate(self.graph, self.candidate), ())
            self.assertEqual(expected, self.candidate)
            setattr(self.parent, field, old)
        tape = Tape.assemble([0., 0., 0.], [instruction("copy", 4, 2, when=3)])
        self.parent.program = RuleProgram(tape, (("x", 2), ("z", 3)), 4, 1)
        self.parent.image = tape
        self.assertEqual(pack_candidate(self.graph, self.candidate), ())
        self.assertEqual(expected, self.candidate)

    def test_capsule_can_support_further_bounded_growth(self):
        self.assertTrue(pack_candidate(self.graph, self.candidate))
        self.candidate.status = "provisional"
        successor = install(self.agent, call("sq", self.candidate.node_id), status="shadow")
        obs = dict(x=0.66, z=12., g=1.)
        value, _ = self.graph.evaluate_node_forward(self.candidate, obs)
        self.assertEqual(pack_candidate(self.graph, successor), (self.candidate.node_id,))
        self.assertEqual(self.graph.evaluate_node_forward(successor, obs)[0], value * value)

    def test_only_fresh_labels_can_complete_packed_review_after_restore(self):
        config = UnifiedKernelConfig(
            max_active_per_port=1, min_shadow_trials=3, enable_capsules=True,
            enable_capacity_shadow=True, enable_fair_review=True,
            enable_paired_readout=True, enable_resource_feedback=True,
            enable_rule_experience=True,
        )
        a = UnifiedSelfGrowingAgent(["x"], kernel_config=config, memory_max_slots=0)
        parent = install(a, ExprNode("var", "x"))
        shadow = install(a, call("sq", parent.node_id), status="shadow")
        nid, old_key = shadow.node_id, shadow.canonical_key
        token = a.kernel.defer(a.predict([2.]))
        for _ in range(3):
            report = a.settle(a.predict([2.]), 4., allow_edits=False)
        self.assertEqual(report["packed"], [nid])
        self.assertNotEqual(old_key, shadow.canonical_key)
        self.assertTrue(a.graph.has_canonical("y", old_key))
        self.assertEqual((shadow.status, shadow.shadow_trials), ("shadow", 0))
        # One new observation, then carry both the old receipt and the
        # partially accumulated comparison through a JSON checkpoint.
        a.settle(a.predict([2.]), 4., allow_edits=False)
        snapshot = json.dumps(_enc_streaming_agent(a), allow_nan=False)
        a = _dec_streaming_agent(json.loads(snapshot))
        review = a.kernel.capacity_review
        before = review.export()
        self.assertEqual(a.preview([2.]).chosen_nodes["y"], parent.node_id)
        a.advance(a.predict([2.]), -700.)
        a.settle(a.predict([2.]), {}, allow_edits=False)
        delayed = a.kernel.resume_delayed(token)
        self.assertNotIn(nid, delayed.shadow_preds["y"])
        a.settle(delayed, 4., allow_edits=False)
        self.assertEqual(review.export(), before)
        self.assertEqual(a.graph.nodes[nid].shadow_trials, 1)
        for _ in range(2):
            f = a.predict([2.])
            self.assertEqual(f.chosen_nodes["y"], parent.node_id)
            report = a.settle(f, 4., allow_edits=False)
        self.assertEqual(report["promoted"], [nid])
        self.assertEqual(report["demoted"], [parent.node_id])
        self.assertEqual(review.stats["paired_steps"], 3)
        self.assertFalse(review.pending)
        self.assertEqual(a.preview([2.]).formal_preds["y"], 4.)

    def test_old_predictions_cannot_undo_the_exchange_in_the_same_step(self):
        config = UnifiedKernelConfig(
            max_active_per_port=2, min_shadow_trials=3, enable_capsules=True,
            enable_capacity_shadow=True,
        )
        for use_evidence in (False, True):
            with self.subTest(use_shadow_evidence=use_evidence):
                a = UnifiedSelfGrowingAgent(["x"], kernel_config=config)
                a.kernel.use_shadow_evidence = use_evidence
                first = install(a, ExprNode("var", "x"))
                incumbent = install(a, call("mul", first.node_id, ExprNode("const", .5)))
                # The old readout favors 'first'. The incumbent still beats it
                # on recent facts, so it would win a wake test on stale labels.
                incumbent.selection_losses = [(200., 300.)] * 16
                child = install(a, call("mul", incumbent.node_id, ExprNode("const", .9)),
                                status="shadow")
                for x in (10., -10.) * 3:
                    frame = a.predict([x])
                    self.assertEqual(frame.chosen_nodes["y"], first.node_id)
                    report = a.settle(frame, .45*x, allow_edits=False)
                self.assertEqual(a.kernel.capacity_review.stats["packed_promoted"], 1)
                self.assertEqual(report["promoted"], [child.node_id])
                self.assertEqual(report["demoted"], [incumbent.node_id])
                self.assertEqual(report["woken"], [])
                self.assertEqual(incumbent.status, "dormant")
                self.assertTrue(child.is_active)
                self.assertEqual(a.preview([10.]).formal_preds["y"], 4.5)
