"""Paired live / private review with real deferred settlement and finite capacity."""
import unittest

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from tests.test_self_growing_v4_paired_study import queue, roundtrip, rule
from tests.test_self_growing_v4_passive import install


def prepared(limit=2, private=True):
    ag = UnifiedSelfGrowingAgent(
        ["x", "z"], ["y"], enable_candidate_review=private, enable_origin_credit=True,
        min_history=100, memory_max_slots=0, kernel_config=UnifiedKernelConfig(
            min_shadow_trials=3, max_shadow_per_port=limit, enable_fair_review=True,
            enable_paired_readout=True, enable_residual_split=True))
    install(ag, ExprNode("var", "z"), "y", "shadow")
    if private:
        study = queue(ag, rule())
        study.pending[0].source = dict(kind="review", port="y", step=0, action="compose",
                                       plan={}, axis="focus_tail", dependency_versions={}, fork_id=0)
    return ag


class TestFairReview(unittest.TestCase):
    def test_same_new_window_both_origins_one_editor_reward(self):
        ag = prepared()
        origin = ag.graph.nodes["n0"].origin_ref
        for x in (1., 1., 30.):
            rep = ag.settle(ag.predict([x, x]), x if x == 30. else 0.)
            ag = roundtrip(ag)
        self.assertFalse(rep["edit_outcome_records"] or rep["promoted"] or rep["rejected"])
        self.assertEqual(ag.graph.nodes["n0"].origin_ref, origin)
        self.assertEqual(set(ag.kernel.fair_review.pending), {"n0"})
        self.assertEqual(set(ag.kernel.retention.pending), {"n1"})
        self.assertFalse(ag.kernel.fair_review.history)
        for t, x in enumerate((10., -10., 10.)):
            for nd in ag.graph.nodes.values():
                self.assertEqual(nd.shadow_trials, t)
                self.assertEqual(len(nd.shadow_gains), t)
            fr = ag.predict([x, x])
            self.assertIsNone(fr.chosen_nodes["y"])
            rep = ag.settle(fr, x, allow_edits=False)
            ag = roundtrip(ag)
        self.assertEqual(set(rep["promoted"]), {"n0", "n1"})
        self.assertEqual([r[0] for r in rep["edit_outcome_records"]], ["n0"])
        self.assertEqual([r[0] for r in rep["review_outcomes"]], ["n1"])
        self.assertFalse(ag.kernel.fair_review.pending or ag.kernel.retention.pending)
        self.assertEqual(ag.kernel.fair_review.stats["promoted"], 1)

    def test_one_slot_follows_evidence_in_either_direction(self):
        for inputs, expected in (([30., 20.], "x"), ([20., 30.], "z")):
            ag = prepared(limit=1)
            for _ in range(2):
                ag.settle(ag.predict([1., 1.]), 0.)
            rep = ag.settle(ag.predict(inputs), 30.)
            nd, = ag.graph.nodes.values()
            self.assertEqual((nd.display(), nd.shadow_trials), (expected, 0))
            self.assertEqual(bool(rep["edit_outcome_records"]), expected == "x")

    def test_no_credit_for_old_tokens_or_unobserved_facts(self):
        ag = prepared(private=False)
        tickets = [ag.kernel.defer(ag.predict([x, x])) for x in (1., 1., 30., 99.)]
        for token, y in zip(tickets, (0., 0., 30.)):
            ag.settle(ag.kernel.resume_delayed(token), y)
        ag = roundtrip(ag)
        self.assertEqual(set(ag.kernel.fair_review.pending), {"n0"})
        frozen = ag.kernel.resume_delayed(tickets[-1])
        self.assertFalse(frozen.shadow_preds["y"])
        ag.settle(frozen, 99.)
        ag.preview([2., 2.])
        ag.advance(ag.predict([2., 2.]), {"y": 2.})
        ag.settle(ag.predict([2., 2.]), {"y": float("nan")})
        self.assertEqual(ag.graph.nodes["n0"].shadow_trials, 0)
        self.assertFalse(ag.kernel.fair_review.history)
        for _ in range(3):
            rep = ag.settle(ag.predict([1., 1000.]), 0.)
        self.assertEqual(rep["rejected"], ["n0"])
        self.assertFalse(ag.kernel.fair_review.pending or ag.kernel.fair_review.history)
        self.assertEqual(ag.kernel.fair_review.stats["reopened"], 1)

    def test_clear_loss_no_reopening_and_one_inconclusive_slot(self):
        for value, count in ((1., 0), (0., 1)):
            ag = prepared()
            for _ in range(3):
                ag.settle(ag.predict([value, value]), 0.)
            self.assertEqual(len(ag.graph.nodes), count)
            self.assertEqual(len(ag.kernel.fair_review.pending) + len(ag.kernel.retention.pending), count)

    def test_no_implicit_research_in_evaluation(self):
        ag = prepared()
        for _ in range(3):
            ag.settle(ag.predict([0., 0.]), 0., allow_edits=False)
        self.assertFalse(ag.graph.nodes or ag.kernel.fair_review.history)
        self.assertFalse(ag.kernel.fair_review.pending or ag.kernel.retention.pending)
