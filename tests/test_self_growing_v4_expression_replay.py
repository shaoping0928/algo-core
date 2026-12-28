"""Regression tests for permissions, bounded replay and evidence-based routing."""
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    ActivityConfig, GraphNode, PassiveConfig, UnifiedKernelConfig, UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.branch_routing import screen_partitions
from core.self_growing.v4.edits import _fit_affine_1d, _fit_linear_2d


def call(op, *args):
    return ExprNode("call", op, args)


def install(agent, expr, *, port="y", scale=1., bias=0., status="consolidated"):
    prog = RuleProgram.compile(expr, scale=scale, bias=bias)
    nd = GraphNode(
        node_id=agent.graph.allocate_node_id(), target_port=port,
        program=prog, image=prog.tape, deps=expr.referenced_vars(), edit_kind="compose",
        origin_ref=agent.kernel.charge_cost(0., phase="edit", kind="test"),
        canonical_key=expr.format(), expr_tree=expr, scale=scale, bias=bias, status=status,
    )
    assert agent.graph.register_node(nd)
    return nd


class TestExpressionReplay(unittest.TestCase):
    def test_gate_only_blocks_cross_port_alias_and_stale_incumbent(self):
        agent = UnifiedSelfGrowingAgent(["g", "x"], ("other", "y"), memory_max_slots=0)
        g, x = ExprNode("var", "g"), ExprNode("var", "x")
        alias = install(agent, call("neg", g), port="other")
        stale = install(agent, ExprNode("var", alias.node_id))
        ed = agent.editor
        ed.gate_only_inputs_by_port["y"] = ("g",)
        self.assertEqual(ed._allowed_sources("y", include_same_port_consolidated=True), ["x"])
        self.assertFalse(ed._allowed_expr("y", call("add", x, ExprNode("var", alias.node_id))))
        self.assertTrue(ed._allowed_expr("y", call("select", g, x, call("neg", x))))
        self.assertFalse(ed._allowed_expr("y", call("select", x, x, ExprNode("var", stale.node_id))))
        self.assertIsNone(ed._edit_tune("y"))
        for g_val in np.tile([-1., 1.], 32):
            agent.settle(agent.predict([g_val, 7.]), {"y": g_val}, allow_edits=False)
        self.assertIsNone(ed._edit_compose("y"))
        self.assertFalse(agent.graph.shadow_nodes("y"))

    def test_screen_falls_back_after_rejecting_bad_side(self):
        y = np.repeat([-5., 5.], 10)
        a, b = np.full(20, -5.), np.full(20, 5.)
        a[10], b[9], b[10] = 4., -4., 5.5
        g = np.sign(y)
        h = g.copy()
        h[9:11] = g[9:11][::-1]
        fit, _ = screen_partitions({"g": g, "h": h}, {"a": a, "b": b}, y, 5)
        self.assertEqual(fit.gate, "h")
        self.assertAlmostEqual(fit.mae, .1)

    def test_rebound_ties_do_not_identify_a_route(self):
        ag = UnifiedSelfGrowingAgent(["g", "a", "b"])
        g, a, b = (ExprNode("var", name) for name in ("g", "a", "b"))
        parent = install(ag, call("select", g, a, b), scale=-1.3, bias=.2, status="dormant")
        left = np.arange(20) % 2 == 0
        x, z = np.zeros(20), np.zeros(20)
        z[:2] = 1.
        cols = {"g": left * 1., "a": x, "b": z, parent.node_id: .2 - 1.3 * np.where(left, x, z)}
        y = .2 - 1.3 * np.where(left, z, x)
        self.assertIsNone(ag.editor._reuse_branch("y", cols, y, None, 5)[0])

    def test_probability_fits_and_holdout_compare_clipped_brier(self):
        x = np.arange(20, dtype=float)
        y = (x % 5 == 0).astype(float)
        score = lambda p: np.mean((np.clip(p, 0., 1.) - y)**2)
        s, b, loss = _fit_affine_1d(x, y, probabilistic=True)
        self.assertAlmostEqual(loss, score(s*x + b))
        u = x / 20.
        w, v, b, loss = _fit_linear_2d(u, u*u, y, probabilistic=True)
        self.assertAlmostEqual(loss, score(w*u + v*u*u + b))
        ag = UnifiedSelfGrowingAgent(["x"], kernel_config=UnifiedKernelConfig(probability_ports=("y",)))
        mat = {"x": np.zeros_like(x)}
        # Predicting zero improves MAE over .2 but worsens Brier.
        self.assertIsNone(ag.editor._register_stateless_candidate(
            "y", "compose", ExprNode("var", "x"), 1., 0., mat, y, mat, y,
        ))
        self.assertFalse(ag.graph.nodes)

    def test_recalled_values_can_propagate_without_becoming_literals(self):
        ag = UnifiedSelfGrowingAgent(["x"], memory_max_slots=0, passive_config=PassiveConfig())
        ag.settle(ag.predict([2.]), -7., allow_edits=False)
        frozen = ag.predict([3.])
        trials = [t for t in frozen.passive.trials if "recall" in t.expr.called_ops()]
        self.assertTrue(any(t.expr.depth() >= 3 for t in trials))
        self.assertTrue(any(t.prediction == 49. for t in trials))
        self.assertTrue(all(t.origin == "memory" for t in trials))
        self.assertLessEqual(frozen.passive.attempts, ag.passive.config.trial_budget)
        self.assertGreaterEqual(frozen.passive.cost, ag.graph.memory.read_cost)
        ag.settle(frozen, 0., allow_edits=False)
        self.assertFalse(any("recall" in e.called_ops() for f in ag.graph.history
                             for e in f.responses.get("y", ())))
        self.assertFalse(ag.graph.nodes)

    def test_smooth_static_signal_does_not_earn_a_state_cell(self):
        for series in (np.arange(48), np.sin(.15 * np.arange(48))):
            ag = UnifiedSelfGrowingAgent(["x"], memory_max_slots=0)
            for x in series:
                ag.settle(ag.predict([x]), float(1.9 * x + 2.), allow_edits=False)
            self.assertIsNone(ag.editor._edit_wire_prev("y"))

    @staticmethod
    def prime(reverse_holdout=False):
        ag = UnifiedSelfGrowingAgent(["a", "b"], memory_max_slots=0,
                                     passive_config=PassiveConfig(trial_budget=24),
                                     activity_config=ActivityConfig())
        data = np.random.default_rng(18723).normal(size=(40, 2))
        targets = np.abs(data[:, 0] * data[:, 1])
        if reverse_holdout:
            targets[30:] = targets[:30].mean()
        for x, y in zip(data, targets):
            ag.settle(ag.predict(x), float(y), allow_edits=False)
        return ag

    def test_independent_request_gets_one_holdout_and_fresh_shadow(self):
        proposed = []
        for reversed_suffix in (False, True):
            ag = self.prime(reversed_suffix)
            ed = ag.editor
            events = []
            ed.on_proposal = lambda port, nid: events.append((port, nid))
            # Deliberately erase the live pool. Membership comes from the fit prefix.
            ag.passive.sites.clear()
            with patch.object(ed, "_register_stateless_candidate",
                              wraps=ed._register_stateless_candidate) as register:
                act, node = ed.maybe_edit_port("y")
            self.assertEqual(act, "compose")
            self.assertEqual(register.call_count, 1)
            self.assertTrue(register.call_args.kwargs["routing"]["passive_request"])
            proposed.append(register.call_args.args[2])
            if reversed_suffix:
                self.assertIsNone(node)
                self.assertEqual(events, [])
                continue
            self.assertEqual(events, [("y", node.node_id)])
            self.assertEqual((node.status, node.shadow_trials), ("shadow", 0))
            self.assertIn(node.node_id, ag.activity.pending)
            for _ in range(ag.kernel.config.min_shadow_trials):
                f = ag.predict([2., -3.])
                self.assertNotEqual(f.chosen_nodes["y"], node.node_id)
                self.assertAlmostEqual(f.shadow_preds["y"][node.node_id], 6.)
                ag.settle(f, 6., allow_edits=False)
            self.assertEqual(node.status, "provisional")
            self.assertEqual(ag.activity.accepted, 1)
        self.assertEqual(proposed[0], proposed[1])

    def test_resource_overrides_are_independent_and_scoped(self):
        ag = self.prime()
        ed = ag.editor
        cfg = ag.activity.config
        ed.control_provider = lambda p: dict(focus_tail=1, deep_compose=0, sparse_surprise=0,
                                             trial_budget=13, passive_priority=0)
        def check(port, **kwargs):
            self.assertTrue(kwargs["focus_tail"])
            self.assertFalse(kwargs["deep_compose"])
            self.assertEqual(ag.activity.config.trial_budget, 13)
        with patch.object(ed.scheduler, "choose_action", return_value="compose"), \
             patch.object(ed, "_edit_compose", side_effect=check) as compose:
            ed.maybe_edit_port("y", plasticity=.9)
            self.assertEqual(compose.call_count, 1)
        self.assertEqual(ag.activity.config, cfg)
