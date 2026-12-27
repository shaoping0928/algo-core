"""Tests for versioned, F1-safe JSON checkpoint save / load & seamless resume."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.self_growing.v4 import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    MetaControlAgent,
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
    audit_meta_rules,
    load_checkpoint,
)
from probes.self_growing.v4_2_hardening_and_control import TrapAvoidanceWorld


class TestV4Checkpoint(unittest.TestCase):
    def test_streaming_agent_save_load_bit_for_bit_resume_equivalence(self) -> None:
        rng = np.random.default_rng(42)
        ag = UnifiedSelfGrowingAgent(
            ["x0", "x1", "x2"],
            ("y0", "y1"),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, seed=42),
            seed=42,
            stream="v4_ckpt_stream",
        )
        for t in range(80):
            x = rng.uniform(-1.5, 1.5, size=3)
            y0 = float(x[0] * x[1] + 0.25 * (t % 7))
            y1 = float(3.5 if (x[0] > 1.1 and x[2] > 0.8) else 0.0)
            ag.settle(ag.predict(x), {"y0": y0, "y1": y1})

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "streaming_agent.json"
            ag.save(ckpt)
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(data["format"], CHECKPOINT_FORMAT)
            self.assertEqual(data["version"], CHECKPOINT_VERSION)
            self.assertEqual(data["kind"], "unified_self_growing_agent")
            self.assertIn("learned_summary", data)
            self.assertIn("graph", data["learned_summary"])

            ag2 = UnifiedSelfGrowingAgent.load(ckpt)
            self.assertEqual(ag.graph.summary(), ag2.graph.summary())

        for t in range(80, 140):
            x = rng.uniform(-1.5, 1.5, size=3)
            y0 = float(x[0] * x[1] + 0.25 * (t % 7))
            y1 = float(3.5 if (x[0] > 1.1 and x[2] > 0.8) else 0.0)
            fr1 = ag.predict(x)
            fr2 = ag2.predict(x)
            for p in ("y0", "y1"):
                self.assertAlmostEqual(fr1.formal_preds[p], fr2.formal_preds[p], places=12)
            ag.settle(fr1, {"y0": y0, "y1": y1})
            ag2.settle(fr2, {"y0": y0, "y1": y1})

        self.assertAlmostEqual(ag.kernel.total_cost_spent, ag2.kernel.total_cost_spent, places=10)
        self.assertEqual(len(ag.graph.memory.cases), len(ag2.graph.memory.cases))
        self.assertEqual(
            {nid: (nd.status, nd.display()) for nid, nd in ag.graph.active_nodes().items()},
            {nid: (nd.status, nd.display()) for nid, nd in ag2.graph.active_nodes().items()},
        )
        assert ag.plasticity_ctrl is not None and ag2.plasticity_ctrl is not None
        self.assertEqual(ag.plasticity_ctrl.summary(), ag2.plasticity_ctrl.summary())

    def test_control_agent_save_load_bit_for_bit_resume_equivalence(self) -> None:
        env1 = TrapAvoidanceWorld(seed=1201)
        ctrl = UnifiedControlAgent(
            obs_dim=2,
            action_space=(0, 1, 2, 3),
            config=UnifiedControlConfig(
                horizon=2,
                cold_start_steps=40,
                memory_max_slots=48,
                max_rollout_seqs=16,
                enable_self_meta=True,
                seed=11,
            ),
            stream="v4_ckpt_ctrl",
        )
        for _ in range(15):
            ctrl.run_episode(env1, max_steps=60, train=True)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "control_agent.json"
            ctrl.save(ckpt)
            loaded_any = load_checkpoint(ckpt)
            self.assertIsInstance(loaded_any, UnifiedControlAgent)
            ctrl2 = UnifiedControlAgent.load(ckpt)

        eval_env1 = TrapAvoidanceWorld(seed=5555)
        eval_env2 = TrapAvoidanceWorld(seed=5555)
        for _ in range(5):
            out1 = ctrl.run_episode(eval_env1, max_steps=60, train=True)
            out2 = ctrl2.run_episode(eval_env2, max_steps=60, train=True)
            self.assertEqual(out1, out2)

        self.assertEqual(ctrl.total_steps, ctrl2.total_steps)
        self.assertEqual(ctrl.system1_steps, ctrl2.system1_steps)
        self.assertEqual(ctrl.system2_steps, ctrl2.system2_steps)
        self.assertEqual(len(ctrl.agent.graph.memory.cases), len(ctrl2.agent.graph.memory.cases))
        self.assertEqual(
            {nid: (nd.status, nd.display()) for nid, nd in ctrl.agent.graph.active_nodes().items()},
            {nid: (nd.status, nd.display()) for nid, nd in ctrl2.agent.graph.active_nodes().items()},
        )

    def test_meta_control_agent_save_load_and_cross_task_transfer_resume(self) -> None:
        rng = np.random.default_rng(77)
        ag = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            ("y0", "y1"),
            enable_self_meta=True,
            plasticity_config=SelfPlasticityConfig(window_steps=6, probe_eps=0.0, seed=77),
            seed=77,
        )
        for phase in range(4):
            for _ in range(110):
                x = rng.uniform(-1.0, 1.0, size=6)
                if phase == 0:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                elif phase == 1:
                    y0, y1 = x[2] ** 2 - 0.5 * x[4], abs(x[0] - x[5])
                elif phase == 2:
                    y0, y1 = abs(x[1] + x[3]), x[4] * x[5]
                else:
                    y0, y1 = x[0] * x[1], x[2] - x[3]
                ag.settle(ag.predict(x), {"y0": float(y0), "y1": float(y1)})

        assert ag.plasticity_ctrl is not None
        self.assertGreaterEqual(len(ag.plasticity_ctrl.meta.active_meta_rules()), 1)
        orig_audit = audit_meta_rules(ag.plasticity_ctrl.meta)

        with tempfile.TemporaryDirectory() as tmp:
            meta_ckpt = Path(tmp) / "meta_brain.json"
            full_ckpt = Path(tmp) / "full_agent.json"
            ag.plasticity_ctrl.meta.save(meta_ckpt)
            ag.save(full_ckpt)

            m1 = MetaControlAgent.load(meta_ckpt)
            m2 = MetaControlAgent.load(full_ckpt)
            self.assertEqual(audit_meta_rules(m1), orig_audit)
            self.assertEqual(audit_meta_rules(m2), orig_audit)

        settled_before = m1.settled_count
        ctrl_new = UnifiedControlAgent(
            obs_dim=2,
            action_space=(0, 1, 2, 3),
            config=UnifiedControlConfig(horizon=2, enable_self_meta=True, seed=5),
            stream="v4_ckpt_transfer",
            shared_meta=m1,
        )
        env = TrapAvoidanceWorld(seed=1305)
        for _ in range(5):
            ctrl_new.run_episode(env, max_steps=60, train=True)
        self.assertGreater(m1.settled_count, settled_before)

    def test_save_rejects_unsettled_f1_pending_step(self) -> None:
        ag = UnifiedSelfGrowingAgent(["x0"], ("y",), seed=0)
        ag.predict(np.array([1.0]))
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "should_fail.json"
            with self.assertRaises(RuntimeError):
                ag.save(ckpt)
            self.assertFalse(ckpt.exists())

    def test_checkpoint_preserves_distinct_shared_meta_and_learning_core_meta(self) -> None:
        from core.self_growing.v4 import LearningCore, MetaControlConfig

        shared_meta = MetaControlAgent(MetaControlConfig(seed=3))
        shared_meta.settled_count = 3
        lc_meta = MetaControlAgent(MetaControlConfig(seed=9))
        lc_meta.settled_count = 9
        core = LearningCore(meta=lc_meta)

        ag = UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            enable_self_meta=True,
            shared_meta=shared_meta,
            learning_core=core,
            seed=3,
        )
        self.assertIsNot(ag.plasticity_ctrl.meta, ag.learning_core.meta)

        ag_shared = UnifiedSelfGrowingAgent(
            ["x0", "x1"],
            ("y",),
            enable_self_meta=True,
            shared_meta=shared_meta,
            learning_core=LearningCore(meta=shared_meta),
            seed=3,
        )
        self.assertIs(ag_shared.plasticity_ctrl.meta, ag_shared.learning_core.meta)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "distinct.json"
            p2 = Path(tmp) / "shared.json"
            ag.save(p1)
            ag_shared.save(p2)

            ag2 = UnifiedSelfGrowingAgent.load(p1)
            assert ag2.plasticity_ctrl is not None and ag2.learning_core is not None
            self.assertIsNot(ag2.plasticity_ctrl.meta, ag2.learning_core.meta)
            self.assertEqual(ag2.plasticity_ctrl.meta.settled_count, 3)
            self.assertEqual(ag2.learning_core.meta.settled_count, 9)

            ag_shared2 = UnifiedSelfGrowingAgent.load(p2)
            assert ag_shared2.plasticity_ctrl is not None and ag_shared2.learning_core is not None
            self.assertIs(ag_shared2.plasticity_ctrl.meta, ag_shared2.learning_core.meta)


if __name__ == "__main__":
    unittest.main()
