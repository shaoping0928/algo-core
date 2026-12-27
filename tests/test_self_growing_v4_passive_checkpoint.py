"""V4 passive-response state and original delayed forecasts survive JSON checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest

from core.self_growing.v4 import (
    PassiveConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)


class TestPassiveCheckpoint(unittest.TestCase):
    def test_disabled_stream_keeps_legacy_checkpoint_and_deferred_format(self):
        agent = UnifiedSelfGrowingAgent(["x"], memory_max_slots=0)
        key = agent.kernel.defer(agent.predict([2.0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = agent.save(Path(tmp) / "legacy.json")
            data = json.loads(path.read_text(encoding="utf-8"))
            payload = data["payload"]
            self.assertNotIn("passive", data["learned_summary"])
            self.assertNotIn("passive", payload)
            self.assertNotIn("passive", payload["kernel"]["_deferred"][0][1])
            restored = UnifiedSelfGrowingAgent.load(path)

        self.assertIsNone(restored.passive)
        receipt = restored.kernel.resume_delayed(key)
        self.assertIsNone(receipt.passive)
        restored.settle(receipt, 1.0, allow_edits=False)
        agent.settle(agent.kernel.resume_delayed(key), 1.0, allow_edits=False)
        self.assertEqual(restored.preview([3.0]), agent.preview([3.0]))

    def test_original_trials_and_site_evidence_resume_without_recharging(self):
        config = PassiveConfig(trial_budget=5, capacity=7, decay=0.83)
        agent = UnifiedSelfGrowingAgent(["x", "z"], memory_max_slots=0, passive_config=config)
        original = agent.predict([1.5, -2.0])
        self.assertTrue(original.passive.trials)
        self.assertGreater(original.passive.cost, 0)
        key = agent.kernel.defer(original)
        # Other labels change the live field before the delayed label arrives.
        for x, z in [(1.0, 2.0), (-2.0, 1.0), (0.5, -3.0)]:
            agent.settle(agent.predict([x, z]), x * z, allow_edits=False)
        self.assertTrue(agent.passive.sites["y"])
        with tempfile.TemporaryDirectory() as tmp:
            path = agent.save(Path(tmp) / "agent.json")
            restored = UnifiedSelfGrowingAgent.load(path)

        self.assertIs(restored.passive.editor, restored.editor)
        self.assertEqual(restored.passive.config, config)
        self.assertEqual(restored.passive.sites, agent.passive.sites)
        self.assertEqual(restored.passive.counters, agent.passive.counters)
        before = agent.kernel.total_cost_spent
        for candidate in (agent, restored):
            receipt = candidate.kernel.resume_delayed(key)
            self.assertEqual(receipt.passive, original.passive)
            candidate.settle(receipt, -3.0, allow_edits=False)
            self.assertEqual(candidate.kernel.total_cost_spent, before)
            with self.assertRaises(RuntimeError):
                candidate.kernel.resume_delayed(key)

        for x, z in [(-1.5, -1.0), (1.0, 3.0), (-2.0, 0.5)]:
            a, b = agent.predict([x, z]), restored.predict([x, z])
            self.assertEqual(a, b)
            self.assertEqual(
                agent.settle(a, x * z, allow_edits=False),
                restored.settle(b, x * z, allow_edits=False),
            )
        self.assertEqual(restored.passive.sites, agent.passive.sites)
        self.assertEqual(restored.passive.counters, agent.passive.counters)

    def test_embedded_control_and_meta_fields_resume_independently(self):
        control = UnifiedControlAgent(
            2, (0, 1), config=UnifiedControlConfig(enable_self_meta=True),
            passive_config=PassiveConfig(),
        )
        agent = control.agent
        obs = {"s0": 1.25, "s1": -0.5, "a": 1.0}
        agent.settle(agent.predict(obs), {"dx0": -0.75, "pain": 0.5}, allow_edits=False)
        meta = agent.plasticity_ctrl.meta
        meta.record_delayed_think({"int_novelty": 0.8}, edit_cost=0.2, royalty_gain=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = control.save(Path(tmp) / "control.json")
            restored = UnifiedControlAgent.load(path).agent

        restored_meta = restored.plasticity_ctrl.meta
        self.assertIsNot(restored.passive, restored_meta.meta_agent.passive)
        self.assertEqual(restored.passive.sites, agent.passive.sites)
        self.assertEqual(restored.preview(obs), agent.preview(obs))
        self.assertEqual(
            restored_meta.credit_pending_burst(1.0, allow_meta_edits=False),
            meta.credit_pending_burst(1.0, allow_meta_edits=False),
        )
        self.assertTrue(meta.meta_agent.passive.sites["meta_voc"])
        self.assertEqual(restored_meta.meta_agent.passive.sites, meta.meta_agent.passive.sites)
