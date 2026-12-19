"""Independent terminal, drift and within-passage checks on anonymous streams."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.concepts import ConceptGraph
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import PassageCredit, StageMacroEdge
from core.arch.stage_entry import entries
from core.arch.stage_partition import Partition


def fit(*, reset=.1, rate=None):
    bridge = StageBridge(min_separation=.05 if rate is None else .5,
                         min_support=1, partition_memory=True)
    graph = ConceptGraph()
    x = graph.add("input", value=0)
    if rate is not None:
        clock = graph.add("input", value=1)
        graph.roots.append(graph.add("abs", graph.add("sub", x, clock)))
    graph.roots.append(graph.add("abs", x))

    def obs(t):
        if rate is None:
            return np.array([reset if t == 11 else .1 * (t % 2)])
        return np.array([.001 * (t % 2), rate * t])

    rows = [Transition(obs(t), 0, obs(t+1), Signal(done=t == 10), ep, t)
            for ep in range(10) for t in range(11)]
    bridge.fit(rows[::-1], concepts=graph)
    return bridge


def single_edge():
    b = StageBridge(demand_review=True, split_credit=True)
    b._obs_dim = b._ext_dim = 1
    b._jump_thresholds = np.array([.5])
    b.admitted = {"done": 0., "jump_0": 1.}
    b._stage_edges["start"] = [StageMacroEdge("start", "jump_0", 0, .5, True, 1., 1., 5)]
    return b


class StageIntegrityTests(unittest.TestCase):
    def test_gaps_duplicates_and_post_terminal_rows_do_not_shift_other_episode_addresses(self):
        tree = ExperienceTree(duration_probe=True)
        replay = []
        for ep in range(5):
            x = np.array([0.] * 4 + [2.] * 5)
            for step in range(8):
                row = Transition(x[step:step+1], 0, x[step+1:step+2],
                                 Signal(done=step == 7), ep, step)
                tree.append(row)
                if step == 2:
                    if ep == 1:
                        continue
                    if ep == 2:
                        replay.append(row)
                    if ep == 3:
                        row = replace(row, signal=Signal(done=True))
                replay.append(row)
        b = StageBridge(min_support=1, rule_memory=True, partition_memory=True)
        b.fit(replay[::-1])
        self.assertEqual(b.memory.episode_ids, (0, 4))
        self.assertEqual(b.transition_counts, {"start": {"jump_0": 2}, "jump_0": {"done": 2}})
        batch = entries(b.memory, tree, ConceptGraph(), False)
        self.assertEqual(batch.indices, (0, 4, 32, 36))
        tree.index_duration_spans(b.cut_schema(), b.memory.segments, replay,
                                  episode_ids=b.memory.episode_ids)
        self.assertEqual(tree.duration_spans["start"]["jump_0"], [(0, 4, 8), (32, 36, 40)])

    def test_resets_cannot_steal_a_motion_proposal_or_create_arrival_coordinates(self):
        small, large = fit(), fit(reset=100.)
        self.assertEqual(small.cut_schema(), large.cut_schema())
        self.assertIn("regime_enter", large.admitted)
        self.assertEqual(len(small.memory.segments), 110)
        self.assertEqual(small.memory.segments, large.memory.segments)
        ends = [p for p in large.memory.segments if p.key_signal == "done"]
        self.assertEqual(len(ends), 10)
        self.assertTrue(all(not p.arrival and not p.crossing_delta for p in ends))

    def test_terminal_cannot_mint_factor_credit_with_either_flag(self):
        for signal, done in ((Signal(done=True), False), (Signal(), True)):
            b = single_edge()
            start, reset = np.zeros(1), np.ones(1)
            b.begin_episode(start)
            route = b.return_key()
            b.record_decision(start, 1, {1: reset})
            self.assertEqual(b.observe_step(start, reset, signal, done, action=1), ("done",))
            self.assertEqual(b.passage_credit[route], PassageCredit(1, 0, 0))
            self.assertIsNone(b.last_settlement["observed_step"])
            self.assertEqual(b.goal_hits, 0)

    def test_drift_cannot_enter_via_separation_projection_or_nested_concepts(self):
        stationary, clock = fit(rate=0.), fit(rate=1.)
        self.assertEqual(stationary.cut_schema(), clock.cut_schema())
        self.assertEqual(len(clock.memory.segments), 10)
        self.assertEqual(len(clock._shared.roots), 1)
        np.testing.assert_array_equal(clock._lead_proj[1], 0.)
        np.testing.assert_allclose(clock._lead_proj[:, 0], stationary._lead_proj[:, 0])
        np.testing.assert_allclose(clock._shared.columns(np.array([[.2, 100.]])), [[.2]])
        self.assertFalse(clock._stage_edges)

    def test_empty_partition_disables_bad_prediction_without_evidence_of_a_new_cut(self):
        b = fit()
        pm = b.partition_memory
        b.admitted = {"done": 0.}
        pm.candidate = Partition.capture(b)
        rows = [Transition(np.zeros(1), 0, np.array([.1]), Signal(), ep, 0) for ep in range(2)]
        pm.forecasts = ({0: np.zeros(1)}, np.ones(1), [{(0, "start"): np.ones(1)}, {}])
        self.assertEqual(pm._compare(b, rows), "fallback")
        self.assertEqual(pm.report["candidate_gain"], 0.)
        self.assertIs(pm.live, pm.candidate)

    def test_a_clock_inside_a_frozen_projection_requires_a_new_trial(self):
        b = single_edge()
        b._obs_dim = 2
        b._jump_thresholds = np.ones(2)
        b._regime_pred = (2, False, .1)
        b._lead_proj = np.array([[1., 0.], [.2, 1.]])
        b.admitted = {"done": 0., "regime_enter": 1.}
        pm = StageBridge(partition_memory=True).partition_memory
        pm.live = Partition.capture(b)
        b._lead_proj = np.array([[1., 0.], [0., 0.]])
        fresh = b.cut_schema()
        rows = [Transition(np.zeros(2), 0, np.ones(2), Signal(), 0, 0)]
        pm.update(b, {0: rows}, drift={1})
        self.assertEqual(pm.report["status"], "invalidated")
        self.assertEqual(pm.candidate.schema, fresh)
        self.assertEqual(b.admitted, {"done": 0.})

    def test_roundoff_is_not_positive_evidence_for_a_nonempty_challenger(self):
        b = fit()
        pm = b.partition_memory
        b.admitted = {"done": 0., "jump_0": 1.}
        pm.candidate = Partition.capture(b)
        rows = [Transition(np.zeros(1), 0, np.array([.1]), Signal(), ep, 0) for ep in range(2)]
        pm.forecasts = ({0: np.zeros(1)}, np.ones(1),
                        [{(0, "start"): np.ones(1)}, {(0, "start"): np.array([1e-15])}])
        self.assertEqual(pm._compare(b, rows), "retained")
        self.assertGreater(pm.report["candidate_gain"], 0.)
        self.assertIsNot(pm.live, pm.candidate)

    def test_reopened_prediction_can_observe_a_later_hit_but_never_issue_control(self):
        b = single_edge()
        initial, loss, target = np.array([.6]), np.array([.4]), np.array([1.])
        b.begin_episode(initial)
        self.assertIsNone(b.demand)
        b.observe_step(initial, loss, Signal(), False)
        trial = b.review_proposal
        self.assertEqual(trial.proposal.stage_signal, "jump_0")
        self.assertFalse(trial.realized)
        self.assertIsNone(b.demand)
        self.assertEqual(b.stage_bonus(target[None])[0], 0.)
        with b.evaluation():
            b.begin_episode(initial)
            b.observe_step(initial, target, Signal(done=True), True)
        self.assertIs(trial, b.review_proposal)
        self.assertFalse(b.review_evidence)
        b.observe_step(loss, loss, Signal(), False)
        self.assertIs(b.review_proposal, trial)
        b.record_decision(loss, 0, {0: target})
        # A painful crossing is still an observed crossing, never a value vote.
        b.observe_step(loss, target, Signal(pain=1.), False, action=0)
        self.assertEqual(b.review_evidence[trial.route], PassageCredit(1, 1, 1))
        self.assertFalse(b.passage_credit)
        self.assertFalse(b._route_beliefs)
        self.assertIsNone(b.review_proposal)

    def test_review_rejects_reset_and_never_overwrites_an_active_request(self):
        b = single_edge()
        initial, loss, reset = np.array([.6]), np.array([.4]), np.array([1.])
        b.begin_episode(initial)
        b.observe_step(initial, loss, Signal(), False)
        route = b.review_proposal.route
        b.observe_step(loss, reset, Signal(done=True), True)
        self.assertEqual(b.review_evidence[route], PassageCredit(1, 0, 0))
        b.begin_episode(loss)
        proposal = b.demand
        b.record_decision(loss, 0, {0: reset})
        b.observe_step(loss, initial, Signal(), False, action=0)
        witness = b._passage_decision
        self.assertIsNotNone(witness)
        b.observe_step(initial, loss, Signal(), False)
        self.assertIs(b.demand, proposal)
        self.assertIs(b._passage_decision, witness)
        self.assertIsNone(b.review_proposal)

    def test_review_cannot_cross_a_change_in_cut_definition(self):
        b = single_edge()
        initial, loss = np.array([.6]), np.array([.4])
        b.begin_episode(initial)
        b.observe_step(initial, loss, Signal(), False)
        self.assertIsNotNone(b.review_proposal)
        b._jump_thresholds[0] = .4
        b.observe_step(loss, np.ones(1), Signal(), False)
        self.assertIsNone(b.review_proposal)
        self.assertFalse(b.review_evidence)
