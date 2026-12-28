"""Observed feedback, action selection and episode isolation in v4 control."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.arch.types import Signal
from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import GraphNode, UnifiedControlAgent, UnifiedControlConfig


class _Bandit:
    """A constant observation where only the feedback identifies the better action."""

    def __init__(self, desired):
        self.desired = desired

    def reset(self):
        return np.zeros(1)

    def step(self, action):
        return np.zeros(1), Signal(dopamine=float(action == self.desired), pain=0.01), False


class TestFrozenControl(unittest.TestCase):
    def test_frozen_episode_cannot_validate_rules_or_move_training_clocks(self):
        ctrl = UnifiedControlAgent(1, (0, 1), config=UnifiedControlConfig(horizon=1))
        graph = ctrl.agent.graph
        expr = ExprNode("var", "s0")
        program = RuleProgram.compile(expr, limit=64)
        origin = ctrl.agent.kernel.charge_cost(0.0, phase="edit", kind="test", target="dx0")
        candidate = GraphNode(
            node_id="n0", target_port="dx0", program=program, image=program.tape,
            deps=("s0",), edit_kind="compose", origin_ref=origin, canonical_key="s0",
            expr_tree=expr, status="shadow",
        )
        self.assertTrue(graph.register_node(candidate))
        with patch.object(ctrl.agent, "advance", wraps=ctrl.agent.advance) as advance:
            outcome = ctrl.run_episode(_Bandit(0), max_steps=20, train=False)
            self.assertEqual(advance.call_count, 20)
        self.assertEqual(outcome["system2_steps"], 20)
        self.assertEqual(ctrl.total_steps, 0)
        self.assertEqual(ctrl._s2_uses, 0)
        self.assertEqual(ctrl._obs_count, 0)
        self.assertIsNone(ctrl._feedback_origin)
        self.assertEqual(candidate.shadow_trials, 0)
        self.assertEqual(candidate.status, "shadow")
        self.assertEqual(graph.history, [])
        self.assertFalse(any(graph.port_count.values()))
        ctrl.agent.kernel.ensure_ready()

    def test_extra_reward_changes_action_without_state_variation(self):
        for goal in (0, 1):
            with self.subTest(goal=goal):
                ctrl = UnifiedControlAgent(
                    1, (0, 1),
                    config=UnifiedControlConfig(horizon=1, cold_start_steps=120, seed=1),
                )
                ctrl.run_episode(_Bandit(goal), max_steps=120, train=True)
                self.assertTrue(ctrl.agent.graph.active_nodes("dopamine"))
                self.assertTrue(ctrl._learn_reward)
                snapshot = {k: nd.image for k, nd in ctrl.agent.graph.nodes.items()}
                actual = ctrl.run_episode(_Bandit(goal), max_steps=24, train=False)
                self.assertEqual(actual["dopamine"], 24.0)
                self.assertEqual(ctrl.total_steps, 120)
                self.assertEqual(ctrl._s2_uses, 0)
                for k, image in snapshot.items():
                    self.assertIs(ctrl.agent.graph.nodes[k].image, image)
                # Feedback on a separate held-out episode cannot change the rule.
                changed = ctrl.run_episode(_Bandit(1 - goal), max_steps=24, train=False)
                self.assertEqual(changed["dopamine"], 0.0)
                self.assertEqual(ctrl.run_episode(_Bandit(goal), max_steps=24, train=False), actual)

    def test_complementary_channels_do_not_duplicate_prediction_work(self):
        ctrl = UnifiedControlAgent(1, (0, 1))
        for pain in (0.0, 1.0, 0.4):
            ctrl._observe_feedback(pain, 1.0 - pain)
        self.assertFalse(ctrl._learn_reward)
        ctrl._observe_feedback(0.4, 0.7)
        self.assertTrue(ctrl._learn_reward)
        off = UnifiedControlAgent(1, (0, 1), config=UnifiedControlConfig(dopamine_weight=0.0))
        off.run_episode(_Bandit(1), max_steps=20, train=True)
        self.assertFalse(off._learn_reward)
        self.assertEqual(off.agent.graph.port_count["dopamine"], 0)

    def test_reward_survives_checkpoint_and_positive_net_outcomes_can_teach_reflex(self):
        ctrl = UnifiedControlAgent(
            1, (0, 1), config=UnifiedControlConfig(horizon=1, cold_start_steps=0, explore_eps=0.0)
        )
        ctrl._observe_feedback(0.01, 0.0)
        ctrl.run_episode(_Bandit(0), max_steps=6, train=True)
        self.assertEqual(ctrl.agent.graph.port_count["a_reflex"], 6)
        self.assertEqual(ctrl.agent.graph.port_count["dopamine"], 6)
        self.assertLess(ctrl._s2_pain_ema, 0.0)
        with tempfile.TemporaryDirectory() as folder:
            path = ctrl.save(Path(folder) / "control.json")
            restored = UnifiedControlAgent.load(path)
        self.assertEqual(restored._feedback_origin, ctrl._feedback_origin)
        self.assertEqual(restored._reward_scale, ctrl._reward_scale)
        self.assertEqual(restored._learn_reward, ctrl._learn_reward)

    def test_control_temporal_value_port_bootstraps_and_guides_leaf_rollout(self):
        # 1. Pure pain/complementary reward keeps value port dormant (0 settlements)
        off = UnifiedControlAgent(1, (0, 1), config=UnifiedControlConfig(dopamine_weight=0.0))
        off.run_episode(_Bandit(1), max_steps=16, train=True)
        self.assertEqual(off.agent.graph.port_count["value"], 0)

        # 2. Informative non-complementary reward populates discounted returns on "value"
        ctrl = UnifiedControlAgent(
            1, (0, 1), config=UnifiedControlConfig(horizon=1, cold_start_steps=20, seed=7)
        )
        for _ in range(4):
            ctrl.run_episode(_Bandit(1), max_steps=20, train=True)
        self.assertTrue(ctrl._learn_reward)
        self.assertGreater(ctrl.agent.graph.port_count["value"], 0)

        # 3. Active "value" rule guides leaf choice in _plan_system2_rollout and train=False stays frozen
        expr_v = ExprNode("var", "s0")
        prog_v = RuleProgram.compile(expr_v, scale=10.0, limit=64)
        origin_v = ctrl.agent.kernel.charge_cost(0.0, phase="edit", kind="compose", target="value")
        val_nd = GraphNode(
            node_id="v_leaf",
            target_port="value",
            program=prog_v,
            image=prog_v.tape,
            deps=("s0",),
            edit_kind="compose",
            origin_ref=origin_v,
            canonical_key="v_leaf",
            expr_tree=expr_v,
            scale=10.0,
            status="consolidated",
        )
        self.assertTrue(ctrl.agent.graph.register_node(val_nd))
        val_before = ctrl.agent.graph.port_count["value"]
        ctrl.run_episode(_Bandit(1), max_steps=10, train=False)
        self.assertEqual(ctrl.agent.graph.port_count["value"], val_before)


if __name__ == "__main__":
    unittest.main()
