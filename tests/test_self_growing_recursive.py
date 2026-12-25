"""End-to-end evidence for replacement, including the proposer itself."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing import ExprNode, KernelConfig, RecursiveConfig, RecursiveRuntime
from core.self_growing.rule_choice import Rule
from probes.self_growing.recursive_growth import run_one, streams


def play(rt, xs, ys):
    return [rt.settle(rt.predict(x), y) for x, y in zip(xs, ys, strict=True)]


def events(rt, kind):
    return [r for r in rt.kernel.ledger.records.values() if r.kind == kind]


class RecursiveTests(unittest.TestCase):
    def test_causal_receipts_and_unseen_suffix(self):
        x, y = streams(13, 128)
        a = RecursiveRuntime(("x", "y"))
        b = RecursiveRuntime(("x", "y"))
        self.assertEqual(play(a, x[:32], y["switch"][:32]),
                         play(b, x[:32], y["product"][:32]))
        p, q = a.predict(x[32]), b.predict(x[32])
        self.assertEqual(p.node_map, q.node_map)
        self.assertEqual(p.shadow_preds, q.shadow_preds)
        self.assertEqual(p.formal_pred, q.formal_pred)
        before = len(a.kernel.ledger.records)
        with self.assertRaises(RuntimeError):
            a.settle(q, 0.)
        with self.assertRaises(ValueError):
            a.settle(p, np.nan)
        with self.assertRaises(RuntimeError):
            a.predict(x[33])
        self.assertEqual(len(a.kernel.ledger.records), before)
        self.assertEqual(a.kernel.fact_clock, 32)
        a.settle(p, y["switch"][32])
        with self.assertRaises(RuntimeError):
            a.settle(p, 0.)
        self.assertEqual(a.kernel.fact_clock, 33)

    def test_confirmation_precedes_use_at_both_levels(self):
        x, y = streams(13, 128)
        rt = RecursiveRuntime(("x", "y"))
        reports = play(rt, x[:32], y["product"][:32])
        self.assertIn("mul(x, y)", reports[7]["trials"])
        self.assertTrue(all(r["answer"] == "memory.baseline" for r in reports[:15]))
        self.assertEqual(reports[15]["answer"], "mul(x, y)")
        self.assertTrue(all(r["policy"] == rt.seed.body.format() for r in reports[:31]))
        review = reports[-1]["review"]
        self.assertEqual((review["start"], review["support"]), (8, 24))
        self.assertLess(review["scores"][review["winner"]], review["scores"][0])
        self.assertNotEqual(rt.policy, rt.seed)
        self.assertEqual(rt.policy.origin.fact.index, 31)
        self.assertEqual(rt.answer.origin.fact.index, 15)
        self.assertEqual(rt.store.short_term[15].chosen_source, "v2_ridge")
        self.assertEqual(rt.store.short_term[16].origin_ref, rt.answer.origin)
        self.assertEqual(rt.store.short_term[16].formal_err, 0.)
        self.assertIn("choice.selected", rt.store.short_term[16].node_map)
        self.assertIn("choice.selected", rt.store.bank.input_ids)
        self.assertIn("choice.selected", rt.fields)
        visible = rt.store.bank.input_values(rt.working)
        self.assertEqual(visible["choice.selected"], rt.store.short_term[-1].node_map["choice.selected"])
        self.assertEqual(visible["memory.prev.x"], x[30, 0])

    def test_learned_policy_rewrites_the_next_policy_shortlist(self):
        x, y = streams(13, 128)
        result = run_one(x, y["product"], "recursive", trace=True)
        self.assertGreaterEqual(result["replacements"], 2)
        self.assertGreater(result["self_changed"], 0)
        self.assertTrue(any(e["self_offers"] != e["seed_offers"] for e in result["events"]
                            if "self_offers" in e))
        # A constant program can change the list simply by retaining input
        # order. Check a strict preference that subsequently gains authority.
        self.assertEqual(result["self_unique"], 0)
        x_long, tasks = streams(13, 384)
        noise = run_one(x_long[:104], tasks["noise"][:104], "recursive", trace=True)
        nomination = next(e for e in noise["events"]
                          if e["index"] == 79 and "self_offers" in e)
        self.assertTrue(nomination["unique_change"])
        self.assertNotIn(nomination["self_offers"][0], nomination["seed_offers"])
        winner = next(e for e in noise["events"] if "review" in e and e["index"] == 103)
        self.assertEqual(winner["policy"], nomination["self_offers"][0])
        self.assertEqual(winner["review"]["start"], 80)
        rt = RecursiveRuntime(("x", "y"))
        play(rt, x, y["product"])
        proposer = next(r for r in events(rt, "propose")
                        if r.target == "policy" and r.ref.fact.index == 31)
        self.assertIn(events(rt, "policy_trial")[0].ref, proposer.parents)
        self.assertIn(proposer.ref, events(rt, "policy_trial")[1].parents)
        self.assertTrue(any(r.details["revisit"] for r in events(rt, "propose")))

    def test_private_learners_and_seed_follow_the_same_initial_prefix(self):
        x, y = streams(13, 80)
        rt = RecursiveRuntime(("x", "y"))
        a = play(rt, x[:32], y["product"][:32])
        b = play(RecursiveRuntime(("x", "y"), adapt=False), x[:32], y["product"][:32])
        self.assertEqual([r["formal_err"] for r in a], [r["formal_err"] for r in b])
        self.assertNotEqual(a[31]["trials"], b[31]["trials"])
        self.assertTrue(rt.shadows)
        for lane in rt.shadows:
            self.assertIsNot(lane.book.rows, rt.live.book.rows)
            self.assertIsNot(lane.book.archive, rt.live.book.archive)
            self.assertIsNot(lane.actions, rt.live.actions)
        old = deepcopy(rt.live.book.rows)
        rt.shadows[0].book.rows.clear()
        self.assertEqual(old, rt.live.book.rows)

    def test_internal_memory_can_be_the_answer_and_is_not_future_data(self):
        x, y = streams(13, 96)
        rt = RecursiveRuntime(("u", "v"))
        reports = play(rt, x, y["lag"])
        self.assertEqual(reports[15]["answer"], "memory.prev.u")
        self.assertEqual(sum(r["formal_err"] for r in reports[16:]), 0.)
        self.assertEqual(rt.store.short_term[-1].node_map["memory.prev.u"], x[-2, 0])
        self.assertEqual(rt.store.short_term[-1].node_map["memory.previous"], y["lag"][-2])

    def test_shadow_recurrence_uses_its_own_last_output(self):
        rt = RecursiveRuntime(("x",), adapt=False, seed=ExprNode("const", 1.))
        body = ExprNode("call", "add", (ExprNode("var", "memory.prediction"), ExprNode("const", 1.)))
        with patch("core.self_growing.recursive.frontier", return_value=(body,)):
            play(rt, [[0.]] * 8, [0.] * 8)
            for i in range(1, 9):
                receipt = rt.predict([0.])
                self.assertEqual(receipt.shadow_preds["trial.0"], float(i))
                self.assertEqual(receipt.chosen_source, "v2_ridge")
                rt.settle(receipt, float(i))
        self.assertEqual(rt.answer.body, body)

    def test_loss_of_evidence_withdraws_before_the_next_block(self):
        rt = RecursiveRuntime(("x",), adapt=False)
        rt.live.answer = Rule(ExprNode("call", "sq", (ExprNode("var", "memory.error"),)))
        rt.live.error = 3.
        rt.live.margin = .1
        p = rt.predict([0.])
        self.assertEqual(p.formal_pred, 9.)
        rt.settle(p, 0.)
        self.assertEqual(events(rt, "withdraw")[0].ref.fact.index, 0)
        self.assertEqual(rt.store.short_term[0].formal_pred, 9.)
        self.assertEqual(rt.predict([0.]).chosen_source, "v2_ridge")
        x, y = streams(19, 384)
        results = play(RecursiveRuntime(("x", "y"), adapt=False), x, y["switch"])
        self.assertLess(max(r["formal_err"] for r in results), 5.)

    def test_all_costs_and_capacity_are_accounted_for(self):
        x, y = streams(17, 128)
        rt = RecursiveRuntime(("x", "y"), config=RecursiveConfig(capacity=2))
        play(rt, x, y["switch"])
        self.assertLessEqual(len(rt.store.short_term), rt.config.history)
        for book in (rt.reviews, rt.live.book):
            self.assertLessEqual(len(book.rows), 2)
            self.assertLessEqual(len(book.archive), 2)
        all_cost = sum(r.cost for r in rt.kernel.ledger.records.values())
        self.assertAlmostEqual(rt.kernel.total_cost_spent, all_cost)
        self.assertAlmostEqual(all_cost, rt.live_cost + rt.review_cost)
        self.assertGreater(rt.review_cost, 0.)
        self.assertTrue(any(e.details["work"] == 0 for e in events(rt, "frontier")
                            if e.target == "answer"))
        for r in events(rt, "policy_trial"):
            self.assertLessEqual(len(r.details["policies"]), 2 + rt.config.challengers)
            self.assertTrue(all(len(batch) <= rt.config.proposals
                                for path in r.details["paths"] for batch in path))

    def test_bad_seeds_and_overcommit_are_rejected_before_first_prediction(self):
        for term in (ExprNode("call", "add"), ExprNode("var", "unknown"),
                     ExprNode("const", np.nan), ExprNode("param", 0)):
            with self.assertRaises(ValueError):
                RecursiveRuntime(("a",), seed=term)
        with self.assertRaises(ValueError):
            RecursiveRuntime(("choice.stop",))
        with self.assertRaises(ValueError):
            RecursiveRuntime(("a",), config=RecursiveConfig(span=1))
        with self.assertRaises(ValueError):
            RecursiveRuntime(("a",), kernel_config=KernelConfig(max_search_trials=7))
