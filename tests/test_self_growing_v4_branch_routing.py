"""Conditional usefulness, frozen computations, and post-proposal evidence."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import GraphNode, PassiveConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.branch_routing import screen_partitions, supported_assignment


def call(name, *args):
    return ExprNode("call", name, args)


def parent(agent):
    gate, a, b = (ExprNode("var", n) for n in ("cue", "a", "b"))
    expr = call("select", call("lt", gate, ExprNode("const", 0.)), a, b)
    prog = RuleProgram.compile(expr, scale=1.3, bias=-0.2)
    node = GraphNode(
        node_id=agent.graph.allocate_node_id(), target_port="y", program=prog,
        image=prog.tape, deps=expr.referenced_vars(), edit_kind="branch",
        origin_ref=agent.kernel.charge_cost(0., phase="edit", kind="test"),
        canonical_key=expr.format(), expr_tree=expr, status="dormant", scale=1.3, bias=-0.2,
    )
    assert agent.graph.register_node(node)
    return node


class TestBranchRouting(unittest.TestCase):
    def test_tied_forecasts_do_not_count_as_directional_support(self):
        left = np.arange(32) < 16
        a, b = np.zeros(32), np.ones(32)
        a[17:] = 1.
        target = np.where(left, a, b)
        self.assertFalse(supported_assignment(left, a, b, target, 5))
        a[17:21] = 0.
        self.assertTrue(supported_assignment(left, a, b, target, 5))

    def test_relative_gain_cannot_hide_absolute_error_on_one_side(self):
        z = np.repeat([-1., 1.], 16)
        target = 5 * z
        # -5 and 6 are a better pair than either alone or the global median.
        # On the right, 6 still loses to the group's own constant.
        mat = {"u": np.full(32, -5.), "v": np.full(32, 6.)}
        fit, cost = screen_partitions({"z": z}, mat, target, 5)
        self.assertIsNone(fit)
        self.assertGreater(cost, 0)
        mat["v"][:] = 5.
        self.assertEqual(screen_partitions({"z": z}, mat, target, 5)[0].mae, 0.)

    def test_gate_only_signal_cannot_return_through_a_derived_value(self):
        agent = UnifiedSelfGrowingAgent(["cue", "x"], ("other", "y"), memory_max_slots=0)
        agent.editor.gate_only_inputs_by_port["y"] = ("cue",)
        expr = call("neg", ExprNode("var", "cue"))
        prog = RuleProgram.compile(expr)
        alias = GraphNode(
            node_id=agent.graph.allocate_node_id(), target_port="other", program=prog,
            image=prog.tape, deps=("cue",), edit_kind="compose",
            origin_ref=agent.kernel.charge_cost(0., phase="edit", kind="test"),
            canonical_key=expr.format(), expr_tree=expr, status="consolidated",
        )
        self.assertTrue(agent.graph.register_node(alias))
        for cue, x in np.random.default_rng(77).normal(size=(64, 2)):
            agent.settle(agent.predict([cue, x]), {"y": cue if x < 0. else -cue}, allow_edits=False)
        editor = agent.editor
        with patch.object(editor, "_fit_branch_leaf", wraps=editor._fit_branch_leaf) as fit:
            editor._edit_branch("y")
        self.assertTrue(fit.called)
        for trial in fit.call_args_list:
            self.assertNotIn("cue", trial.args[0])
            self.assertNotIn(alias.node_id, trial.args[0])

    def test_wide_screen_retains_gates_and_requires_two_supported_sides(self):
        rng = np.random.default_rng(7)
        mat = {f"p{i}": rng.normal(50, 1, 48) for i in range(150)}
        mat["a"], mat["b"] = rng.normal(size=(2, 48))
        mat["g"] = np.tile([-50., 50.], 24)
        y = np.where(mat["g"] < 0, mat["b"], mat["a"])
        fit, work = screen_partitions(mat, mat, y, 5)
        self.assertEqual((fit.gate, fit.left, fit.right), ("g", "b", "a"))
        self.assertEqual(fit.mae, 0.)
        self.assertGreater(work, len(mat))
        rare = np.r_[-np.ones(4), np.ones(44)]
        self.assertIsNone(screen_partitions({"z": rare}, mat, y, 5)[0])

    def test_rebind_requires_both_sides_and_respects_leaf_permissions(self):
        agent = UnifiedSelfGrowingAgent(["cue", "a", "b"])
        old = parent(agent)
        rng = np.random.default_rng(52)
        a, b = rng.normal(size=(2, 48))
        left = np.arange(48) % 2 == 0
        mat = {"a": a, "b": b, "cue": np.where(left, -1., 1.),
               old.node_id: 1.3 * np.where(left, a, b) - .2}
        new = 1.3 * np.where(left, b, a) - .2
        choose = agent.editor._reuse_branch
        self.assertIs(choose("y", mat, new, None, 5)[0], old)
        self.assertIsNone(choose("y", mat, 1.3 * a - .2, None, 5)[0])
        agent.editor.gate_only_inputs_by_port["y"] = ("b",)
        self.assertIsNone(choose("y", mat, new, None, 5)[0])
        agent.editor.gate_only_inputs_by_port["y"] = ("cue",)
        old.status = "archived"
        self.assertIsNone(choose("y", mat, new, None, 5)[0])

    def test_single_holdout_and_fresh_shadow_for_reused_leaves(self):
        for valid in (True, False):
            agent = UnifiedSelfGrowingAgent(["a", "cue", "b"], memory_max_slots=0)
            rng = np.random.default_rng(210)
            for step in range(64):
                a, b = rng.normal(size=2)
                gate = 1 if step % 2 else -1
                switch = 28 <= step and (step < 48 or valid)
                y = 1.3 * (a if (gate < 0) ^ switch else b) - .2
                agent.settle(agent.predict([a, gate, b]), y, allow_edits=False)
            # Install the dormant fixture after replay, so kernel wake-up cannot
            # alter the history being used to check this one proposal.
            old = parent(agent)
            editor = agent.editor
            with patch.object(editor, "_register_stateless_candidate",
                              wraps=editor._register_stateless_candidate) as register:
                node = editor._edit_branch("y")
            self.assertEqual(register.call_count, 1)
            self.assertEqual(register.call_args.kwargs["routing"]["rebound_from"], old.node_id)
            self.assertEqual(old.status, "dormant")
            if not valid:
                self.assertIsNone(node)
                continue
            self.assertEqual((node.status, node.shadow_trials), ("shadow", 0))
            self.assertEqual((node.scale, node.bias), (1.3, -.2))
            self.assertEqual(node.expr_tree.args[1:], old.expr_tree.args[1:][::-1])
            self.assertNotEqual(old.origin_ref, node.origin_ref)
            for _ in range(agent.kernel.config.min_shadow_trials):
                f = agent.predict([1., 1., -1.])
                self.assertNotEqual(f.chosen_nodes["y"], node.node_id)
                self.assertAlmostEqual(f.shadow_preds["y"][node.node_id], 1.1)
                agent.settle(f, 1.1, allow_edits=False)
            self.assertEqual(node.status, "provisional")

    def test_response_membership_is_frozen_at_fit_time_and_checkpointed(self):
        agent = UnifiedSelfGrowingAgent(["a", "b", "c"], passive_config=PassiveConfig(), memory_max_slots=0)
        rng = np.random.default_rng(105)
        for _ in range(60):
            a, b, c = rng.normal(size=3)
            agent.settle(agent.predict([a, b, c]), a+b if a*c < 0 else a-b, allow_edits=False)
        self.assertTrue(any(f.responses for f in agent.graph.history))
        agent.editor.reuse_branches = False
        with tempfile.TemporaryDirectory() as tmp:
            restored = UnifiedSelfGrowingAgent.load(agent.save(Path(tmp) / "agent.json"))
        self.assertEqual(agent.graph.history, restored.graph.history)
        self.assertFalse(restored.editor.reuse_branches)
        # Responses occurring exclusively in validation or in the live pool
        # must not be smuggled into an earlier fitting slice.
        for f in restored.graph.history[:45]:
            f.responses.clear()
        editor = restored.editor
        editor._edit_branch("y")
        rows = [r for r in restored.kernel.ledger.records.values() if r.kind == "branch"]
        self.assertEqual(rows[-1].details["response_trials"], 0)
        node = agent.editor._edit_branch("y")
        self.assertIsNotNone(node)
        self.assertEqual(node.status, "shadow")
        self.assertTrue(agent.kernel.ledger.records[node.origin_ref].details["response_branch"])
        self.assertEqual(node.shadow_trials, 0)

    def test_forbidden_input_never_returns_as_gate_or_replayed_leaf(self):
        agent = UnifiedSelfGrowingAgent(["x", "u", "z"], passive_config=PassiveConfig())
        for row in np.random.default_rng(44).normal(size=(48, 3)):
            agent.settle(agent.predict(row), row[0] * row[1], allow_edits=False)
        agent.editor.forbidden_inputs_by_port["y"] = ("x",)
        agent.editor.gate_only_inputs_by_port["y"] = ("x",)
        with patch.object(agent.editor, "_register_stateless_candidate", return_value=None) as register:
            agent.editor._edit_branch("y")
        self.assertNotIn("x", register.call_args.args[2].referenced_vars())
        self.assertNotIn("x", register.call_args.args[5])
