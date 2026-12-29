import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import ExprNode


def _matrices(seed=0):
    rng = np.random.default_rng(seed)

    def rows(n):
        x = rng.uniform(-2, 2, (n, 3))
        y = x[:, 0] * x[:, 1] + x[:, 2]
        return {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]}, y

    mt, yt = rows(50)
    mv, yv = rows(20)
    return mt, yt, mv, yv


def _expr():
    return ExprNode(
        "call", "add",
        (ExprNode("call", "mul", (ExprNode("var", "x0"), ExprNode("var", "x1"))),
         ExprNode("var", "x2")),
    )


class SharedComputationTests(unittest.TestCase):
    def _agent(self, *, enabled: bool, targets=("y",), **kwargs):
        config = UnifiedKernelConfig(
            enable_shared_computations=enabled,
            min_shadow_trials=2,
            min_shadow_util_gain=0.001,
            min_shadow_rel_err_drop=0.01,
            min_shadow_win_rate=0.0,
            **kwargs,
        )
        return UnifiedSelfGrowingAgent(
            ["x0", "x1", "x2"], targets, kernel_config=config,
            min_history=10, memory_max_slots=0,
        )

    def test_flag_off_keeps_single_port_node(self):
        ag = self._agent(enabled=False)
        mt, yt, mv, yv = _matrices()
        node = ag.editor._register_stateless_candidate(
            "y", "compose", _expr(), 1.0, 0.0, mt, yt, mv, yv, trials_used=1
        )
        self.assertIsNotNone(node)
        self.assertEqual(node.target_port, "y")
        self.assertEqual(len(ag.graph.nodes), 1)

    def test_shadow_support_and_readout_promotion(self):
        ag = self._agent(enabled=True)
        mt, yt, mv, yv = _matrices()
        node = ag.editor._register_stateless_candidate(
            "y", "compose", _expr(), 1.0, 0.0, mt, yt, mv, yv, trials_used=1
        )
        self.assertIsNotNone(node)
        shared = [nd for nd in ag.graph.nodes.values() if nd.target_port is None]
        self.assertEqual(len(shared), 1)
        shared_id = shared[0].node_id
        self.assertIn(shared_id, node.deps)
        self.assertEqual(shared[0].status, "shadow")
        self.assertEqual(node.status, "shadow")

        frame = ag.preview({"x0": 2.0, "x1": 3.0, "x2": 4.0})
        self.assertAlmostEqual(frame.shadow_preds["y"][node.node_id], 10.0)
        self.assertNotIn(shared_id, frame.node_values)
        self.assertEqual(frame.formal_preds["y"], 0.0)

        rng = np.random.default_rng(4)
        for _ in range(6):
            obs = {"x0": float(rng.uniform(-2, 2)),
                   "x1": float(rng.uniform(-2, 2)),
                   "x2": float(rng.uniform(-2, 2))}
            y = obs["x0"] * obs["x1"] + obs["x2"]
            fr = ag.predict(obs)
            ag.settle(fr, {"y": y}, allow_edits=False)

        self.assertEqual(ag.graph.nodes[shared_id].target_port, None)
        self.assertEqual(ag.graph.nodes[shared_id].status, "provisional")
        self.assertEqual(node.status, "provisional")
        final = ag.predict({"x0": 2.0, "x1": 3.0, "x2": 4.0})
        self.assertIn(shared_id, final.node_values)
        self.assertAlmostEqual(final.formal_preds["y"], 10.0)
        self.assertGreater(ag.graph.nodes[shared_id].royalty_gain, 0.0)

        # Removing every consumer lets the global maintenance pass retire the
        # orphaned port-independent computation node.
        ag.graph.nodes[node.node_id].status = "archived"
        ag.kernel._enforce_homeostasis()
        self.assertFalse(ag.graph.nodes[shared_id].is_active)

    def test_second_port_can_use_shared_computation(self):
        ag = self._agent(enabled=True, targets=("y", "z"))
        mt, yt, mv, yv = _matrices()
        node_y = ag.editor._register_stateless_candidate(
            "y", "compose", _expr(), 1.0, 0.0, mt, yt, mv, yv, trials_used=1
        )
        shared_id = next(nid for nid, nd in ag.graph.nodes.items() if nd.target_port is None)
        rng = np.random.default_rng(4)
        for _ in range(6):
            obs = {"x0": float(rng.uniform(-2, 2)),
                   "x1": float(rng.uniform(-2, 2)),
                   "x2": float(rng.uniform(-2, 2))}
            y = obs["x0"] * obs["x1"] + obs["x2"]
            fr = ag.predict(obs)
            ag.settle(fr, {"y": y, "z": 0.0}, allow_edits=False)
        self.assertEqual(ag.graph.nodes[shared_id].status, "provisional")

        # z reuses the port-independent computation with its own readout.
        mt_z = dict(mt)
        mt_z[shared_id] = mt["x0"] * mt["x1"]
        mv_z = dict(mv)
        mv_z[shared_id] = mv["x0"] * mv["x1"]
        z_expr = ExprNode("call", "mul", (ExprNode("var", shared_id), ExprNode("const", 2.0)))
        node_z = ag.editor._register_stateless_candidate(
            "z", "compose", z_expr, 1.0, 0.0, mt_z, mt_z["x0"] * mt_z["x1"] * 2.0,
            mv_z, mv_z["x0"] * mv_z["x1"] * 2.0, trials_used=1,
        )
        self.assertIsNotNone(node_z)
        self.assertIn(shared_id, node_z.deps)
        frame = ag.predict({"x0": 2.0, "x1": 3.0, "x2": 4.0})
        self.assertIn(shared_id, frame.node_values)

    def test_checkpoint_roundtrip_with_shared_computation(self):
        ag = self._agent(enabled=True)
        mt, yt, mv, yv = _matrices()
        node = ag.editor._register_stateless_candidate(
            "y", "compose", _expr(), 1.0, 0.0, mt, yt, mv, yv, trials_used=1
        )
        rng = np.random.default_rng(4)
        for _ in range(6):
            obs = {"x0": float(rng.uniform(-2, 2)),
                   "x1": float(rng.uniform(-2, 2)),
                   "x2": float(rng.uniform(-2, 2))}
            y = obs["x0"] * obs["x1"] + obs["x2"]
            fr = ag.predict(obs)
            ag.settle(fr, {"y": y}, allow_edits=False)
        shared = next(nd for nd in ag.graph.nodes.values() if nd.target_port is None)
        path = Path(tempfile.gettempdir()) / "v4_shared_computation_test.json"
        try:
            ag.save(path)
            restored = UnifiedSelfGrowingAgent.load(path)
            nd = restored.graph.nodes[shared.node_id]
            self.assertIsNone(nd.target_port)
            self.assertEqual(nd.status, shared.status)
            a = ag.preview({"x0": 2.0, "x1": 3.0, "x2": 4.0})
            b = restored.preview({"x0": 2.0, "x1": 3.0, "x2": 4.0})
            self.assertEqual(a.formal_preds, b.formal_preds)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
