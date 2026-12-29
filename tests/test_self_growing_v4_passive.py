"""Causal, bounded passive activity, with no formal prediction authority."""
from copy import deepcopy
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import (
    GraphNode, PassiveConfig, UnifiedControlAgent, UnifiedSelfGrowingAgent,
)


def install(agent, expr, port="y", status="consolidated"):
    prog = RuleProgram.compile(expr, limit=64)
    ref = agent.kernel.charge_cost(0, phase="edit", kind="test", target=port)
    node = GraphNode(
        node_id=agent.graph.allocate_node_id(), target_port=port, program=prog,
        image=prog.tape, deps=expr.referenced_vars(), edit_kind="compose",
        origin_ref=ref, canonical_key=expr.format(), expr_tree=expr, status=status,
    )
    assert agent.graph.register_node(node)
    return node


class TestPassiveResponse(unittest.TestCase):
    def test_meta_idle_still_recombines_and_verifies_without_issuing_edits(self):
        agent = UnifiedSelfGrowingAgent(["a", "b"], passive_config=PassiveConfig(trial_budget=24),
                                        enable_self_meta=True)
        x, y = ExprNode("var", "a"), ExprNode("var", "b")
        incumbent = install(agent, ExprNode("call", "add", (x, y)))
        alt = ExprNode("call", "sub", (x, y))
        agent.plasticity_ctrl.plasticity["y"] = 0.0
        frozen = agent.predict([4, 2])
        self.assertEqual(frozen.formal_preds["y"], 6)
        self.assertEqual(frozen.chosen_nodes["y"], incumbent.node_id)
        candidate = next(t for t in frozen.passive.trials if t.expr == alt)
        self.assertEqual(candidate.prediction, 2)
        self.assertFalse(agent.passive.sites)
        report = agent.settle(frozen, 2)
        self.assertEqual(report["edits"]["y"], "meta_idle")
        self.assertEqual(agent.passive.sites["y"][alt.canonical_key()].gain, 1)
        self.assertEqual(len(agent.graph.nodes), 1)
        self.assertFalse(agent.edit_history)
        self.assertEqual(incumbent.live_uses, 1)
        with self.assertRaises(RuntimeError):
            agent.settle(frozen, 6)

    def test_cold_response_with_edits_off_grows_compositions_and_cools(self):
        agent = UnifiedSelfGrowingAgent(["x", "z"], passive_config=PassiveConfig(
            capacity=5, trial_budget=20, decay=0.5))
        first = agent.predict([2., 1.])
        self.assertTrue(any(t.expr.depth() == 2 for t in first.passive.trials))
        keys = [t.expr.canonical_key() for t in first.passive.trials]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertLessEqual(len(keys), first.passive.attempts)
        self.assertLessEqual(first.passive.attempts, 20)
        agent.settle(first, 0.0, allow_edits=False)
        self.assertTrue(agent.passive.sites["y"])
        self.assertLessEqual(len(agent.passive.sites["y"]), 5)
        for _ in range(10):
            frozen = agent.predict([2., 1.])
            self.assertEqual(frozen.passive.attempts, 0)
            agent.settle(frozen, 0.0, allow_edits=False)
        self.assertFalse(agent.passive.sites["y"])
        self.assertFalse(agent.graph.nodes)

    def test_dormant_and_nested_rules_can_reactivate_neighbors_without_waking(self):
        x, right = ExprNode("var", "l"), ExprNode("var", "r")
        left = ExprNode("call", "sq", (ExprNode("call", "mul", (x, right)),))
        add = ExprNode("call", "add", (left, right))
        sub = ExprNode("call", "sub", (left, right))
        branch = ExprNode("call", "select", (x, add, right))
        for expr, status in ((add, "dormant"), (branch, "consolidated")):
            with self.subTest(status=status):
                a = UnifiedSelfGrowingAgent(["l", "r"], passive_config=PassiveConfig(trial_budget=96))
                node = install(a, expr, status=status)
                f = a.preview([2., 3.])
                self.assertTrue(any(t.expr == sub and t.prediction == 33 for t in f.passive.trials))
                self.assertEqual(node.status, status)
                self.assertEqual(node.live_uses, 0)

    def test_no_credit_for_empty_or_nonfinite_labels_or_read_only_calls(self):
        agent = UnifiedSelfGrowingAgent(["x"], ("u", "v"), passive_config=PassiveConfig())
        before = agent.summary()
        preview = agent.preview([2.])
        self.assertEqual(agent.summary(), before)
        self.assertEqual(agent.kernel.total_cost_spent, 0)
        frozen = agent.predict([2.])
        self.assertEqual(preview, frozen)
        with self.assertRaises(RuntimeError):
            agent.enable_passive(None)
        agent.advance(frozen, {"u": 7.})
        self.assertEqual(agent.kernel.total_cost_spent, frozen.passive.cost)
        self.assertFalse(agent.passive.sites)
        agent.settle(agent.predict([2.]), {"v": float("nan")}, allow_edits=False)
        self.assertFalse(agent.passive.sites)
        frozen = agent.predict([3.])
        agent.settle(frozen, {"u": 3.0}, allow_edits=False)
        self.assertEqual(set(agent.passive.sites), {"u"})
        self.assertEqual(agent.passive.counters["verified"],
                         sum(t.port == "u" for t in frozen.passive.trials))

    def test_memory_is_prior_port_history_and_frozen_before_next_label(self):
        agent = UnifiedSelfGrowingAgent(["x"], passive_config=PassiveConfig())
        agent.settle(agent.predict([2.]), 7., allow_edits=False)
        frozen = agent.predict([2.])
        retrieval = next(t for t in frozen.passive.trials if t.origin == "memory")
        self.assertEqual(retrieval.prediction, 7.)
        agent.settle(frozen, -5., allow_edits=False)
        self.assertEqual(retrieval.prediction, 7.)
        self.assertFalse(agent.graph.memory.cases)

    def test_real_ties_supply_accuracy_but_no_comparative_penalty(self):
        a = UnifiedSelfGrowingAgent(["x"], passive_config=PassiveConfig())
        install(a, ExprNode("var", "x"))
        for x in (2.0, 3.0, 4.0):
            a.settle(a.predict([x]), x, allow_edits=False)
        site = a.passive.sites["y"][("var", "x")]
        self.assertEqual((site.trials, site.comparisons), (3, 0))
        self.assertEqual((site.credit, site.gain), (1., 0.))

    def test_forbidden_transitive_and_isolated_inputs_cannot_drive_trials(self):
        a = UnifiedSelfGrowingAgent(["x", "z"], ("u", "v"), passive_config=PassiveConfig())
        dep = install(a, ExprNode("var", "z"), "u")
        a.editor.forbidden_inputs_by_port["v"] = ("z",)
        a.editor.gate_only_inputs_by_port["u"] = ("x",)
        frozen = a.predict([2., 3.])
        for trial in frozen.passive.trials:
            self.assertEqual(trial.expr.referenced_vars(), ("x" if trial.port == "v" else "z",))
        a.settle(frozen, {"u": 1., "v": 1.}, allow_edits=False)
        a.editor.forbidden_inputs_by_port.clear()
        a.editor.isolate_target_ports = True
        self.assertFalse(any(dep.node_id in t.expr.referenced_vars() for t in a.preview([4., 5.]).passive.trials))
        a.editor.forbidden_inputs_by_port["v"] = ("x", "z")
        self.assertFalse(any(t.port == "v" for t in a.preview([4., 5.]).passive.trials))

    def test_control_cannot_retrieve_current_action_as_its_own_prediction(self):
        a = UnifiedControlAgent(2, (0, 1), passive_config=PassiveConfig()).agent
        b = deepcopy(a)
        x, y = (a.predict({"s0": 0., "s1": 0., "a": 0.}),
                b.predict({"s0": 0., "s1": 0., "a": 1.}))
        for port in ("pain", "a_reflex"):
            actual = [t for t in x.passive.trials if t.port == port]
            self.assertTrue(actual)
            self.assertEqual(actual, [t for t in y.passive.trials if t.port == port])

    def test_invalid_settings(self):
        for kwargs in ({"capacity": 0}, {"decay": 1.}, {"trial_budget": -1}, {"history_span": False}):
            with self.assertRaises(ValueError):
                PassiveConfig(**kwargs)

    def test_passive_metabolic_fatigue_throttles_quiet_steps_and_wakes_on_surprise(self):
        import tempfile
        from pathlib import Path

        ag = UnifiedSelfGrowingAgent(["x", "z"], passive_config=PassiveConfig(trial_budget=8, decay=0.9))
        install(ag, ExprNode("var", "x"))
        # Zero-win low-pressure steps with varying inputs build local fatigue and throttle passive trials
        for i in range(10):
            v = 1.0 + 0.5 * i
            fr = ag.predict([v, 1.0])
            ag.settle(fr, v, allow_edits=False)
        self.assertGreaterEqual(ag.passive.fatigue["y"], 4)
        throttled_preview = ag.preview([3.0, -1.0])
        self.assertLess(throttled_preview.passive.attempts, 8)
        throttled = ag.predict([3.0, -1.0])
        self.assertEqual(throttled_preview.passive.attempts, throttled.passive.attempts)
        ag.advance(throttled, 3.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "passive_fatigue.json"
            ag.save(ckpt)
            restored = UnifiedSelfGrowingAgent.load(ckpt)
            self.assertEqual(restored.passive.fatigue, ag.passive.fatigue)

        # Surprise residual spike immediately restores full trial budget
        ag.settle(ag.predict([2.0, 1.0]), 50.0, allow_edits=False)
        woken = ag.preview([4.0, 2.0])
        self.assertGreater(woken.passive.attempts, throttled.passive.attempts)
