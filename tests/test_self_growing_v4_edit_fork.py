"""One hypothetical edit must agree with a live edit and leave no trace."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.self_growing.v4.activity import ActivityConfig
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.edit_fork import fork_edit
from core.self_growing.v4.graph import GraphNode, HistoryFrame
from core.self_growing.v4.learning_core import LearningCore
from core.self_growing.v4.memory import WritePolicy
from core.self_growing.v4.passive import PassiveConfig


def _agent(*, memory=False):
    agent = UnifiedSelfGrowingAgent(
        ("x", "z"), seed=11, learning_core=LearningCore(), enable_self_meta=True,
        activity_config=ActivityConfig(), passive_config=PassiveConfig(),
        memory_max_slots=12 if memory else 0,
    )
    rng = np.random.default_rng(23)
    for i in range(64):
        x, z = rng.normal(size=2)
        if memory:
            x = i % 4
            y = (-3., 3., -1., 1.)[x]
        else:
            y = x * z
        agent.settle(agent.predict((x, z)), y, allow_edits=False)
    return agent


def _state(agent):
    return (json.dumps(_enc_streaming_agent(agent), sort_keys=True),
            tuple(agent.kernel.ledger.ordered_refs))


class TestEditFork(unittest.TestCase):
    def _compare(self, agent, control, **context):
        editor = agent.editor
        hooks = ("on_attempt", "on_proposal", "control_provider", "maybe_edit_port")
        before = _state(agent)
        memory = []
        trap = Mock(side_effect=AssertionError("fork called an owner hook"))
        with patch.multiple(editor, **dict.fromkeys(hooks, trap)), patch.object(
            HistoryFrame, "__deepcopy__", trap, create=True
        ):
            action, proposal, cost = fork_edit(editor, "y", control, context, memory_out=memory)
            repeat, other, work = fork_edit(editor, "y", control, context)
        self.assertEqual(before, _state(agent))
        self.assertEqual((action, cost), (repeat, work))
        self.assertEqual(getattr(proposal, "canonical_key", None), getattr(other, "canonical_key", None))
        self.assertEqual(len(memory), int(isinstance(proposal, WritePolicy)))
        start = agent.kernel.total_cost_spent
        with patch.object(editor, "on_proposal", None):
            actual, live = editor.maybe_edit_port("y", control=control, **context)
        self.assertEqual(action, actual)
        self.assertAlmostEqual(cost, agent.kernel.total_cost_spent - start)
        self.assertIs(type(proposal), type(live))
        if proposal is not None:
            self.assertIsNot(proposal, live)
            self.assertEqual(proposal.canonical_key, live.canonical_key)
            self.assertEqual(proposal.created_step, live.created_step)
            self.assertNotIn(proposal.origin_ref, agent.kernel.ledger.ordered_refs)
        return proposal, cost, memory

    def test_repeated_activity_search_and_failed_edit_cost(self):
        agent = _agent()
        controls = dict(passive_priority=0, deep_compose=1, trial_budget=36)
        node, cost, _ = self._compare(agent, controls, force_think=True)
        self.assertIsInstance(node, GraphNode)
        self.assertGreater(cost, 0)
        self.assertGreater(agent.activity.trials, 0)
        self.assertTrue(agent.activity.sites["y"])
        self.assertEqual(node.display(), agent.graph.nodes[node.node_id].display())
        node.status = "archived"
        self.assertEqual(agent.graph.nodes[node.node_id].status, "shadow")
        # Re-proposing the same rule can use real trials without yielding a node.
        duplicate, cost, _ = self._compare(agent, controls, force_think=True)
        self.assertIsNone(duplicate)
        self.assertGreater(cost, 0)

    def test_memory_snapshot_includes_seeds_but_does_not_alias_previous_cases(self):
        agent = _agent(memory=True)
        controls = dict(passive_priority=0, sparse_surprise=1)
        _, first = agent.editor.maybe_edit_port("y", control=controls, force_think=True)
        self.assertIsInstance(first, WritePolicy)
        first.status = "archived"
        bank = agent.graph.memory
        old_case = next(iter(bank.cases.values()))
        proposal, cost, snapshots = self._compare(agent, controls, force_think=True)
        self.assertIsInstance(proposal, WritePolicy)
        self.assertGreater(cost, 0)
        private, = snapshots
        self.assertIs(private.policies[proposal.policy_id], proposal)
        self.assertTrue(private.cases_for_policy(proposal.policy_id))
        self.assertEqual(list(private.cases), list(bank.cases))
        for key, case in private.cases.items():
            np.testing.assert_array_equal(case.key_vec, bank.cases[key].key_vec)
            self.assertEqual(case.value, bank.cases[key].value)
        private.cases[old_case.case_id].key_vec[:] = -99
        private.policies[first.policy_id].shadow_gains.append(999)
        self.assertTrue(np.all(old_case.key_vec != -99))
        self.assertNotIn(999, first.shadow_gains)

    def test_contextual_prior_is_read_only_and_passive_replay_works(self):
        agent = _agent()
        strategy = agent.learning_core.strategy
        context = np.zeros(strategy.dim)
        for _ in range(8):
            strategy.update("branch", context, .2)
        strategy.strategy_agent.graph.invalidate_topo()
        controls = dict(passive_priority=0)
        before = _state(agent)
        result = fork_edit(agent.editor, "y", controls, dict(force_think=True, edit_context=context))
        self.assertIsNone(strategy.strategy_agent.graph._topo_cache)
        self.assertEqual(before, _state(agent))
        self.assertEqual(result[0], "branch")
        self._compare(agent, controls, force_think=True, edit_context=context)
        fresh = _agent()
        node, _, _ = self._compare(fresh, dict(passive_priority=1), force_think=True)
        self.assertIsInstance(node, GraphNode)
        self.assertEqual(fresh.activity.trials, 0)

    def test_stateful_proposal_keeps_port_permissions_and_private_registers(self):
        agent = UnifiedSelfGrowingAgent(("x", "z"), seed=0, memory_max_slots=0)
        total = 0.
        for x, z in np.random.default_rng(52).normal(size=(63, 2)):
            total += x
            agent.settle(agent.predict((x, z)), total, allow_edits=False)
        agent.editor.non_temporal_ports.add("y")
        action, _, _ = fork_edit(agent.editor, "y", {}, dict(force_think=True))
        self.assertNotEqual(action, "wire_prev")
        agent.editor.non_temporal_ports.clear()
        agent.editor.forbidden_inputs_by_port["y"] = ("x",)
        _, restricted, _ = fork_edit(agent.editor, "y", {}, dict(force_think=True))
        if restricted is not None:
            self.assertNotIn("x", restricted.deps)
        agent.editor.forbidden_inputs_by_port.clear()
        node, _, _ = self._compare(agent, {}, force_think=True)
        self.assertTrue(node.stateful)
        self.assertIn("x", node.deps)
        live = agent.graph.nodes[node.node_id]
        obs = {"x": 2., "z": 1.}
        read = agent.graph.evaluate_node_forward
        self.assertAlmostEqual(read(live, obs)[0], read(node, obs)[0])
        agent.graph.step_node_feedback(node, obs, total + 3.)
        self.assertNotAlmostEqual(read(live, obs)[0], read(node, obs)[0])

    def test_idle_has_no_cost_and_does_not_call_meta(self):
        agent = _agent()
        before = _state(agent)
        self.assertEqual(fork_edit(agent.editor, "y", {}, dict(plasticity=.1)), ("meta_idle", None, 0.))
        self.assertEqual(before, _state(agent))
