"""Causal trial funding, missing evidence and scope of learned budget rules."""
from math import fsum
import unittest
from unittest.mock import patch

from core.self_growing import ExprNode, FundingConfig, KernelConfig, RecursiveConfig, RecursiveRuntime
from core.self_growing.funding import Estimate
from probes.self_growing.funding_audit import run_one
from probes.self_growing.recursive_growth import streams


def play(rt, xs, ys):
    return [rt.settle(rt.predict(x), y) for x, y in zip(xs, ys, strict=True)]


def events(rt, kind, target="answer"):
    return {op.ref.fact.index: op for op in rt.kernel.ledger.records.values()
            if op.kind == kind and op.target == target and op.status == "executed"}


class FundingTests(unittest.TestCase):
    def test_forecasts_need_revealed_outcomes_and_strict_improvement(self):
        cfg = FundingConfig(evidence=2)
        model = Estimate(ExprNode("var", "error"))
        one = ExprNode("const", 1.)
        with patch("core.self_growing.funding.frontier", return_value=(one,)) as edit:
            for target in (1., None, None, 1.):
                self.assertEqual(model.issue({"error": 0.}, cfg, 5)[0], 0.)
                with self.assertRaises(RuntimeError):
                    model.issue({"error": 1.}, cfg, 5)
                model.settle(target, cfg)
            edit.assert_called_once()
            self.assertEqual(model.current, one)
            with self.assertRaises(RuntimeError):
                model.settle(1., cfg)
        with patch("core.self_growing.funding.frontier", return_value=(model.seed,)):
            for _ in range(2):
                model.issue({"error": 0.}, cfg, 5)
                self.assertFalse(model.settle(.5, cfg))
        self.assertEqual(model.current, one)

    def test_zero_grant_precedes_frontier_and_keeps_risk_observable(self):
        rt = RecursiveRuntime(("x",), funding=FundingConfig(reserve=ExprNode("const", 0.)))
        with patch("core.self_growing.recursive.frontier") as edit:
            play(rt, [[0.]] * 32, [1., -1.] * 16)
            edit.assert_not_called()
        self.assertFalse(rt.shadows)
        self.assertFalse(events(rt, "frontier"))
        for target in ("answer", "policy"):
            grants = events(rt, "allocate", target)
            for grant in grants.values():
                self.assertEqual(grant.details["slots"], 0)
                self.assertGreater(grant.cost, 0.)
                self.assertEqual(grant.details["value_trial"]["support"], 0)
            for i, op in events(rt, "payoff", target).items():
                d = op.details
                self.assertGreater(d["exposure"], 0.)
                self.assertIsNone(d["recovered"])
                self.assertEqual(d["cost"], 0.)
                self.assertIn(grants[i - d["support"]].ref, op.parents)
        self.assertEqual(events(rt, "allocate")[23].details["risk_trial"]["support"], 2)
        self.assertEqual(rt.live.funding.missing, 3)
        self.assertEqual(rt.review_funding.missing, 1)

    def test_stop_after_a_grant_costs_work_without_observing_a_benefit(self):
        rt = RecursiveRuntime(("x",), adapt=False, seed=ExprNode("var", "stop"),
                              funding=FundingConfig(reserve=ExprNode("const", 1.)))
        play(rt, [[0.]] * 16, [0.] * 16)
        paid = events(rt, "payoff")[15].details
        self.assertGreater(paid["slots"], 0)
        self.assertGreater(paid["cost"], 0.)
        self.assertIsNone(paid["recovered"])
        self.assertFalse(events(rt, "allocate", "policy"))
        self.assertEqual(rt.review_cost, 0.)

    def test_private_estimates_and_visible_allocations(self):
        x, y = streams(13, 384)
        rt = RecursiveRuntime(("u", "v"), funding=FundingConfig())
        last = play(rt, x[:8], y["product"][:8])[-1]
        self.assertTrue(any(lane.role == "budget" for lane in rt.shadows))
        for lane in rt.shadows:
            self.assertIsNot(lane.funding.value, rt.live.funding.value)
            self.assertIsNot(lane.funding.risk.losses, rt.live.funding.risk.losses)
            self.assertNotEqual(lane.funding.pending.ref, rt.live.funding.pending.ref)
        receipt = rt.predict(x[8])
        for k, v in last["allocation"].items():
            self.assertIn(k, rt.fields)
            self.assertEqual(receipt.node_map[k], v)
            self.assertEqual(rt.store.bank.input_values(rt.working)[k], v)
        rt.settle(receipt, y["product"][8])
        self.assertFalse(events(rt, "payoff"))

    def test_stability_then_resumption_only_after_observed_errors(self):
        x, y = streams(13, 384)
        a, b = (RecursiveRuntime(("x", "y"), funding=FundingConfig()) for _ in range(2))
        self.assertEqual(play(a, x[:96], y["switch"][:96]), play(b, x[:96], y["product"][:96]))
        self.assertFalse(a.shadows)
        self.assertEqual(a.answer.body.format(), "mul(x, y)")
        for i in range(23, 96, 8):
            self.assertEqual(events(a, "allocate")[i].details["slots"], 0)
        self.assertEqual(events(a, "payoff")[23].details["recovered"], 0.)
        self.assertIsNone(events(a, "payoff")[31].details["recovered"])
        self.assertEqual(events(a, "allocate")[31].details["value_trial"]["support"], 2)
        play(a, x[96:104], y["switch"][96:104])
        play(b, x[96:104], y["product"][96:104])
        self.assertGreater(events(a, "allocate")[103].details["slots"], 0)
        self.assertEqual(events(b, "allocate")[103].details["slots"], 0)

    def test_learned_budget_cannot_veto_its_own_independent_review(self):
        x, y = streams(13, 384)
        rt = RecursiveRuntime(("x", "y"), funding=FundingConfig())
        reports = play(rt, x[:328], y["switch"][:328])
        choices = events(rt, "allocate")
        review = events(rt, "allocate", "policy")[295]
        self.assertNotEqual(choices[295].details["reserve"], rt.funding.reserve.format())
        self.assertEqual(review.details["reserve"], rt.funding.reserve.format())
        self.assertGreater(review.details["slots"], 0)
        for i in (295, 303, 311):
            self.assertEqual(choices[i].details["slots"], 0)
        result = reports[319]["review"]
        j = result["winner"]
        self.assertEqual((result["start"], result["support"]), (296, 24))
        self.assertEqual(result["roles"][j], "budget")
        self.assertLess(result["scores"][j], result["scores"][0])
        self.assertEqual(reports[319]["policy"], reports[318]["policy"])
        self.assertIn(rt.live.reserve.origin, choices[319].parents)
        self.assertIn("mul(x, y)", reports[319]["trials"])
        self.assertEqual(reports[319]["answer"], "memory.baseline")
        self.assertEqual(reports[327]["answer"], "mul(x, y)")
        self.assertAlmostEqual(rt.live_cost + rt.review_cost, rt.kernel.total_cost_spent)
        self.assertAlmostEqual(fsum(r.cost for r in rt.kernel.ledger.records.values()),
                               rt.kernel.total_cost_spent)

    def test_ablation_and_offline_comparison_do_not_change_decisions(self):
        x, y = streams(13, 384)
        raw = run_one(x, y["switch"], FundingConfig(), raw=True)
        choices = {e["index"]: e for e in raw.pop("events")
                   if e["kind"] == "allocate" and e["target"] == "answer"}
        self.assertEqual(raw, run_one(x, y["switch"], FundingConfig()))
        self.assertEqual((choices[295]["seed_slots"], choices[295]["slots"]), (3, 0))
        self.assertGreater(raw["opened_by_edit"], 0)
        self.assertGreater(raw["skipped_by_edit"], 0)
        for cfg in (FundingConfig(learn=False), FundingConfig(evolve=False)):
            row = run_one(x[:128], y["switch"][:128], cfg)
            self.assertEqual(row["budget_branches"], 0)
            self.assertEqual(row["changed_slots"], 0)
            if not cfg.learn:
                self.assertEqual(row["answer_risk_changes"] + row["answer_value_changes"], 0)

    def test_price_limits_the_frontier_before_scoring(self):
        for price, expected in ((0., 3), (1., 1), (2., 0)):
            rt = RecursiveRuntime(("x",), config=RecursiveConfig(price=price), adapt=False,
                                  funding=FundingConfig(reserve=ExprNode("const", .04)))
            play(rt, [[0.]] * 8, [1.] * 8)
            self.assertEqual(events(rt, "allocate")[7].details["slots"], expected)
            width = events(rt, "frontier")[7].details["width"] if expected else 0
            self.assertEqual(width, 8 * expected)

    def test_validation_and_disabled_compatibility(self):
        for kw in (dict(edits=0), dict(evidence=False), dict(learn=1), dict(evolve=None),
                   dict(reserve=ExprNode("var", "actual_y")), dict(reserve=ExprNode("call", "add")),
                   dict(reserve=ExprNode("const", float("nan")))):
            with self.assertRaises(ValueError):
                FundingConfig(**kw)
        with self.assertRaises(ValueError):
            RecursiveRuntime(("x",), funding=FundingConfig(), kernel_config=KernelConfig(max_search_trials=155))
        with self.assertRaises(ValueError):
            RecursiveRuntime(("funding.slots",), funding=FundingConfig())
        rt = RecursiveRuntime(("funding.slots",))
        self.assertNotIn("allocation", rt.settle(rt.predict([1.]), 0.))
