"""Causal prediction evidence, authority and inference-only V4 state changes."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.self_growing.v4 import GraphNode, UnifiedKernelConfig, UnifiedSelfGrowingAgent, WritePolicy
from core.self_growing.v4.edits import _build_wire_prev_program


def _tracker(agent, state=0.0, status="provisional"):
    graph = agent.graph
    nid = graph.allocate_node_id()
    program, deps, label = _build_wire_prev_program("add_accum", None, state)
    node = GraphNode(
        node_id=nid, target_port="y", program=program, image=program.tape,
        deps=deps, edit_kind="wire_prev", canonical_key=nid, stateful=True,
        origin_ref=agent.kernel.charge_cost(0, phase="edit", kind="test", target="y"),
        status=status, label=label,
    )
    assert graph.register_node(node)
    return node


class TestForecastAuthority(unittest.TestCase):
    def test_preview_and_advance_are_not_training(self):
        ag = UnifiedSelfGrowingAgent(["x"])
        active = _tracker(ag, 1.0)
        shadow = _tracker(ag, 0.0, "shadow")
        before = ag.preview([2.0])
        self.assertEqual(before.formal_preds["y"], 1.0)
        self.assertEqual(ag.kernel.total_cost_spent, 0.0)
        with self.assertRaises(RuntimeError):
            ag.advance(before, 0.0)
        for k in range(24):
            fr = ag.predict([k])
            self.assertEqual(fr.formal_preds["y"], float(1 - k % 2))
            with self.assertRaises(RuntimeError):
                ag.preview([0.0])
            with self.assertRaises(ValueError):
                ag.advance(fr, float("nan"))
            ag.advance(fr, float(k % 2))
            with self.assertRaises(RuntimeError):
                ag.settle(fr, 1.0)
        self.assertEqual(ag.kernel.step_clock, 24)
        self.assertEqual(ag.graph.port_count["y"], 0)
        self.assertFalse(ag.graph.history)
        self.assertEqual(active.live_uses, 0)
        self.assertEqual(shadow.shadow_trials, 0)
        self.assertFalse(active.selection_losses or shadow.selection_losses)
        self.assertEqual(ag.preview([0]).shadow_preds["y"][shadow.node_id], 1.0)

    def test_provisional_lucky_run_cannot_beat_reliable_probability_forecast(self):
        ag = UnifiedSelfGrowingAgent(["x"], kernel_config=UnifiedKernelConfig(probability_ports=("y",)))
        stable = _tracker(ag, 0.2, "consolidated")
        recent = _tracker(ag, 1.0)
        for k in range(60):
            ag.kernel._record_selection_loss(stable, float(k % 5 == 0), 0.2, 0.5)
        for k in range(9):
            ag.kernel._record_selection_loss(recent, float(k != 0), 1.0, 0.5)
        self.assertLess(sum(v for v, _ in recent.selection_losses) / 9, 0.16)
        self.assertEqual(ag.preview([0]).chosen_nodes["y"], stable.node_id)
        for _ in range(80):
            ag.kernel._record_selection_loss(recent, 1.0, 1.0, 0.5)
        self.assertEqual(len(recent.selection_losses), 64)
        self.assertEqual(ag.preview([0]).chosen_nodes["y"], recent.node_id)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.json"
            ag.save(path)
            copy = UnifiedSelfGrowingAgent.load(path)
            self.assertEqual(copy.kernel.config.probability_ports, ("y",))
            self.assertEqual(copy.graph.nodes[recent.node_id].selection_losses, recent.selection_losses)
            self.assertEqual(copy.preview([0]).chosen_nodes["y"], recent.node_id)

    def test_paired_harm_abstains_but_alternatives_keep_learning(self):
        ag = UnifiedSelfGrowingAgent(["x"])
        nd = _tracker(ag, 1.0)
        nd.selection_losses = [(1.0, 0.1)] * 16
        prediction = ag.predict([0])
        self.assertIsNone(prediction.chosen_nodes["y"])
        ag.settle(prediction, 0.0, allow_edits=False)
        self.assertEqual(nd.live_uses, 0)
        self.assertEqual(len(nd.selection_losses), 17)
        self.assertEqual(nd.selection_losses[-1], (1.0, 0.0))

    def test_shadow_receives_one_error_per_fact(self):
        ag = UnifiedSelfGrowingAgent(["x"])
        nd = _tracker(ag, 0.5, "shadow")
        ag.settle(ag.predict([0]), 1.0, allow_edits=False)
        for _ in range(8):
            ag.settle(ag.predict([0]), 1.0, allow_edits=False)
        self.assertEqual(len(nd.selection_losses), 9)
        self.assertEqual(nd.recent_errs, [0.5] + [0.0] * 8)

    def test_memory_must_earn_its_override_on_the_same_probability_loss(self):
        ag = UnifiedSelfGrowingAgent(["x"], kernel_config=UnifiedKernelConfig(probability_ports=("y",)))
        ag.graph.port_mean["y"] = 0.25
        mem = ag.graph.memory
        p = WritePolicy(
            policy_id="m", target_port="y", key_names=("x",), key_scale=np.ones(1),
            payload_kind="actual", gate_kind="always_novel", gate_threshold=0.0,
            match_radius=0.1, canonical_key="x", status="consolidated",
            origin_ref=ag.kernel.charge_cost(0, phase="edit", kind="test"),
        )
        mem.policies[p.policy_id] = p
        mem.maybe_write(p, {"x": 1.0}, actual_y=0.0, base_pred=0.25, step=0)
        # Many small wins do not pay for confident, high-loss exceptions.
        p.live_gains = [0.02, 0.02, -0.5] * 6
        p.live_hits = len(p.live_gains)
        f = ag.predict([1.0])
        self.assertEqual(f.formal_preds["y"], 0.0)
        ag.settle(f, 1.0, allow_edits=False)
        expected = 0.75**2 - 1.0 - ag.kernel.config.cost_weight * mem.read_cost
        self.assertAlmostEqual(p.live_gains[-1], expected)
        self.assertEqual(p.status, "dormant")
        self.assertIsNone(ag.preview([1.0]).chosen_memory_hits["y"])

    def test_probability_port_edits_align_with_brier_and_ridge(self):
        ag = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), kernel_config=UnifiedKernelConfig(probability_ports=("y",)), min_history=16, seed=17)
        rng = np.random.default_rng(17)
        # Noisy binary probability target p(y=1|x) = 0.1 + 0.8 * (x0 > 0)
        for _ in range(48):
            x = rng.uniform(-1.0, 1.0, size=2)
            p = 0.85 if x[0] > 0.0 else 0.10
            y = 1.0 if rng.random() < p else 0.0
            ag.settle(ag.predict(x), y, allow_edits=False)

        cand = ag.editor._edit_compose("y")
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertLessEqual(abs(cand.scale), 5.0)
        self.assertIn("x0", cand.deps)
        # The noisy first window has positive average gain but a negative
        # paired Brier lower bound. Require more *future* evidence in this case.
        for i in range(3 * ag.kernel.config.min_shadow_trials):
            x = rng.uniform(-1.0, 1.0, size=2)
            p = 0.85 if x[0] > 0.0 else 0.10
            y = 1.0 if rng.random() < p else 0.0
            frozen = ag.predict(x)
            pred = frozen.shadow_preds["y"][cand.node_id]
            ag.settle(frozen, y, allow_edits=False)
            self.assertAlmostEqual(cand.selection_losses[-1][0], (y - pred) ** 2)
            if i + 1 == ag.kernel.config.min_shadow_trials:
                self.assertIn(cand.node_id, ag.graph.shadow_nodes("y"))
                self.assertFalse(ag.graph.active_nodes("y"))
            if cand.is_active:
                break
        self.assertIn(cand.node_id, ag.graph.active_nodes("y"))
        gains = np.asarray(cand.shadow_gains)
        self.assertGreater(gains.mean() - gains.std(ddof=1) / np.sqrt(len(gains)), 0.)

    def test_wire_prev_static_ablation_rejects_iid_shortcuts(self):
        # Static i.i.d. arithmetic stream must NOT promote prev(S)*a or prev(S)*x0
        ag_static = UnifiedSelfGrowingAgent(["a", "b"], ("y",), min_history=16, seed=23)
        rng = np.random.default_rng(23)
        for _ in range(40):
            a = float(rng.integers(1, 8))
            b = float(rng.integers(1, 8))
            ag_static.settle(ag_static.predict([a, b]), a * b, allow_edits=False)
        # Static ablation prevents stateful wiring when a*b explains y statically
        node_static = ag_static.editor._edit_wire_prev("y")
        self.assertIsNone(node_static)

        # Genuine slow drift + stateless drive MUST still be accepted by _edit_wire_prev
        ag_drift = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), min_history=16, seed=29)
        bias = 0.0
        for t in range(48):
            x = rng.uniform(-1.0, 1.0, size=2)
            bias += 0.25
            ag_drift.settle(ag_drift.predict(x), float(x[0] + bias), allow_edits=False)
        node_drift = ag_drift.editor._edit_wire_prev("y")
        self.assertIsNotNone(node_drift)
        assert node_drift is not None
        self.assertTrue(node_drift.stateful)
