"""Imagined control must use the same pre-fact path evidence as streaming."""
import json
import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4.agent import UnifiedControlAgent, UnifiedControlConfig, _RolloutState
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.kernel import UnifiedKernelConfig
from tests.test_self_growing_v4_control_paths import _case, _rule


def trained(ports, local=True):
    ctrl = UnifiedControlAgent(
        1, (0, 1), config=UnifiedControlConfig(horizon=1),
        kernel_config=UnifiedKernelConfig(enable_local_evidence=local,
            min_shadow_trials=3, demote_min_uses=50))
    agent = ctrl.agent
    rules = {}
    for port in ports:
        gate = "a" if port in ("dx0", "dopamine") else "s0"
        expr = ExprNode("call", "select", (
            ExprNode("var", gate), ExprNode("const", 1.), ExprNode("const", 10.)))
        rules[port] = (_rule(ctrl, port, ExprNode("const", 0.)), _rule(ctrl, port, expr))
    for g in (0., 1., 0., 1., 0., 1.):
        agent.settle(agent.predict([g, g]), {p: g for p in ports}, allow_edits=False)
    return ctrl, rules


class TestControlLocal(unittest.TestCase):
    def test_reflex_and_arrival_readout_are_causal_and_read_only(self):
        ctrl, rules = trained(("dx0", "a_reflex", "pain", "value", "dopamine"))
        ctrl._learn_reward = True
        ctrl._reward_scale = 1.
        ctrl._ctrl_mask[:] = 0.
        before = json.dumps(_enc_streaming_agent(ctrl.agent), sort_keys=True)
        for g in (0, 1):
            action, winner, cost = ctrl._eval_system1_reflex([g], ())
            self.assertEqual((action, winner), (g, rules["a_reflex"][g].node_id))
            self.assertAlmostEqual(cost, sum(ctrl.agent.preview([g, g]).active_costs["a_reflex"].values()))
        action, cost = ctrl._plan_system2_rollout(np.zeros(1), ())
        self.assertEqual(action, 1)
        self.assertEqual((ctrl.last_plan.arrival_pain, ctrl.last_plan.leaf_value), (1., 1.))
        self.assertAlmostEqual(ctrl.last_plan.gap, ctrl.config.risk_discount)
        self.assertEqual(set(ctrl.last_plan.used),
                         {n.node_id for p in rules if p != "a_reflex" for n in rules[p]})
        expected = sum(sum(costs.values()) for g in (0., 1.)
                       for p, costs in ctrl.agent.preview([g, g]).active_costs.items() if p != "a_reflex")
        self.assertAlmostEqual(cost, expected)
        self.assertEqual(json.dumps(_enc_streaming_agent(ctrl.agent), sort_keys=True), before)

    def test_memory_replaces_only_its_own_row(self):
        ctrl, rules = trained(("dx0",))
        policy = _case(ctrl, "dx0", 1., .25)
        chain, _, chosen = ctrl._select_rollout_nodes()
        branch = _RolloutState()
        state, _ = ctrl._step_dynamics_batch(np.array([[0.], [1.]]), None, np.array([0., 1.]),
                                             chain, chosen, branch=branch)
        np.testing.assert_allclose(state[:, 0], [0., 1.25])
        self.assertEqual(branch.used, {policy.policy_id, rules["dx0"][0].node_id})
        self.assertEqual(policy.live_hits, 0)

    def test_no_local_evidence_retains_global_chain_and_restrictions(self):
        ctrl, rules = trained(("dx0", "a_reflex"), local=False)
        self.assertEqual(ctrl._eval_system1_reflex([1.], ())[0], 0)
        self.assertEqual(ctrl._select_rollout_nodes()[0], [rules["dx0"][0].node_id])
        ctrl, rules = trained(("dx0", "a_reflex", "value"))
        rules["value"][1].status = "provisional"
        ctrl.agent.editor.forbidden_inputs_by_port.update(dx0=("a",), a_reflex=("a", "s0"))
        self.assertEqual(ctrl._eval_system1_reflex([1.], ())[0], 0)
        chain, _, chosen = ctrl._select_rollout_nodes()
        self.assertEqual(chain, [rules["dx0"][0].node_id])
        self.assertEqual(chosen["value"], rules["value"][0].node_id)
