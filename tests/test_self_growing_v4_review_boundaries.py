"""Review capacity, validation lifetimes and isolation of old forecasts."""
from dataclasses import replace
import unittest

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from tests.test_self_growing_v4_candidate_retention import prepared
from tests.test_self_growing_v4_origin_credit import _rule
from tests.test_self_growing_v4_paired_study import queue, roundtrip
from tests.test_self_growing_v4_review_candidate import private_memory


def _agent(*, slots=5, min_history=100):
    return UnifiedSelfGrowingAgent(
        ["x", "z"], ["y"], seed=1, min_history=min_history, memory_max_slots=slots,
        enable_candidate_review=True, kernel_config=UnifiedKernelConfig(
            min_shadow_trials=3, max_shadow_per_port=1, enable_fair_review=True,
            enable_paired_readout=True))


def _memory_trial(agent):
    trial = queue(agent, private_memory()).pending[0]
    trial.source = dict(kind="review", port="y", step=agent.kernel.step_clock,
                        action="cultivate_memory", plan={}, axis="focus_tail",
                        dependency_versions={}, fork_id=0)
    return trial


def _admit_memory(agent):
    trial = _memory_trial(agent)
    agent.kernel.regulation.study.pending.pop(0)
    trial.advantages = [0.] * agent.kernel.config.min_shadow_trials
    agent.kernel.retention.offer(trial)
    policy, = agent.graph.memory.shadow_policies("y").values()
    return policy


class TestReviewBoundaries(unittest.TestCase):
    def test_live_editor_cannot_spend_a_slot_held_by_memory_review(self):
        ag = _agent(min_history=24)
        for i in range(64):
            ag.settle(ag.predict([i, i % 3]), i + 2., allow_edits=False)
        self.assertIn("branch", ag.editor._feasible_edits("y"))
        _admit_memory(ag)
        before = ag.kernel.total_cost_spent
        action, proposal = ag.editor.maybe_edit_port("y", force_think=True, control={})
        self.assertEqual(action, "idle")
        self.assertIsNone(proposal)
        self.assertFalse(ag.graph.shadow_nodes("y"))
        self.assertEqual(ag.kernel.total_cost_spent, before)

    def test_four_failed_hits_then_no_more_matches_free_the_uncertain_slot(self):
        ag = _agent()
        policy = _admit_memory(ag)
        for i in range(4):
            ag.settle(ag.predict([i % 3, 0.]), 0., allow_edits=False)
        self.assertEqual(policy.shadow_hits, 4)
        self.assertEqual(policy.status, "shadow")
        for i in range(4, 4 + 2 * ag.graph.memory.grace_steps):
            rep = ag.settle(ag.predict([i, 0.]), 0., allow_edits=False)
            self.assertFalse(rep["edit_outcome_records"])
        self.assertFalse(ag.graph.memory.shadow_policies("y"))
        self.assertFalse(ag.kernel.retention.pending or ag.kernel.fair_review.uncertain_busy(ag.kernel, "y"))
        self.assertEqual(ag.kernel.retention.stats["rejected"], 1)
        self.assertFalse(ag.graph.memory.cases)

    def test_delayed_receipts_cannot_train_a_same_step_replacement(self):
        ag = _agent(slots=0)
        parent = _rule(ag.kernel, "y", "x")
        _rule(ag.kernel, "y", parent.node_id, "z")
        tickets = [ag.kernel.defer(ag.predict([1., 1.])) for _ in range(3)]
        ag = roundtrip(ag)
        k = ag.kernel
        # Same public ID and creation clock, different origin operation.
        nid = parent.node_id
        ag.graph.nodes[nid] = replace(ag.graph.nodes[nid], origin_ref=k.charge_cost(
            0., phase="edit", kind="replace"))
        for ticket in tickets:
            ag.settle(k.resume_delayed(ticket), 1., allow_edits=False)
        self.assertEqual(k.paired_readout.comparisons, 0)
        self.assertFalse(ag.graph.nodes[nid].selection_losses)
        ag.settle(ag.predict([1., 1.]), 1., allow_edits=False)
        self.assertEqual(k.paired_readout.comparisons, 1)

    def test_in_memory_snapshot_and_forks_own_independent_trial_evidence(self):
        ag = prepared()
        state = _enc_streaming_agent(ag)
        left, right = _dec_streaming_agent(state), _dec_streaming_agent(state)
        ag.settle(ag.predict([10.]), 10., allow_edits=False)
        left.settle(left.predict([2.]), 0., allow_edits=False)
        left.kernel.regulation.study.pending[0].source["plan"]["new"] = True
        for model, expected in ((ag, [10.]), (left, [-2.]), (right, []),
                                (_dec_streaming_agent(state), [])):
            trial = model.kernel.regulation.study.pending[0]
            self.assertEqual(trial.n, len(expected))
            self.assertEqual(trial.advantages, expected)
            self.assertEqual("new" in trial.source["plan"], model is left)

    def test_same_tick_memory_and_live_graph_compete_for_the_last_slot(self):
        # The private memory maps 0, 1, 2 to 3, 4, 5. On the second stream
        # the graph has the stronger evidence instead. Neither gets authority.
        for z, y, memory_wins in [((0., 0., 5.), (3., 4., 5.), True),
                                  ((1., 1., 30.), (0., 0., 30.), False)]:
            with self.subTest(memory_wins=memory_wins):
                ag = _agent()
                node = _rule(ag.kernel, "y", "z", status="shadow")
                _memory_trial(ag)
                for i in range(3):
                    rep = ag.settle(ag.predict([i, z[i]]), y[i])
                self.assertFalse(rep["promoted"])
                self.assertEqual(len(ag.graph.memory.shadow_policies("y")), int(memory_wins))
                self.assertEqual(len(ag.graph.shadow_nodes("y")), int(not memory_wins))
                self.assertEqual(node.node_id in rep["rejected"], memory_wins)
                self.assertEqual(bool(ag.kernel.retention.pending), memory_wins)
                self.assertEqual(bool(ag.kernel.fair_review.pending), not memory_wins)
                if memory_wins:
                    pol, = ag.graph.memory.shadow_policies("y").values()
                    self.assertEqual((pol.shadow_steps, pol.shadow_hits), (0, 0))
                else:
                    self.assertEqual(node.shadow_trials, 0)
