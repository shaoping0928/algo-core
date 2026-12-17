import json
import unittest

from core.arch.discovery_budget import DiscoveryBudget
from core.arch.residual_search import ResidualRuleSearch


def learner(name, **settings):
    return ResidualRuleSearch(target=name, window=4, interval=4, width=1, trials=1,
                              confirmations=2, **settings)


def commit(model, x, actual):
    model.predict((x,), 0., learn=True)
    model._commit_settlement(*model._prepare_settlement(actual))


class DiscoveryBudgetTests(unittest.TestCase):
    def test_no_work_before_settlement_or_with_ambiguous_targets(self):
        budget = DiscoveryBudget(2)
        a, b = learner("same"), learner("same")
        with self.assertRaises(ValueError):
            budget.discover({0: a, 1: b})
        a.predict((1.,), 0., learn=True)
        with self.assertRaises(RuntimeError):
            budget.discover({0: a})
        self.assertEqual(budget.report(), {})

    def test_only_eligible_targets_compete_and_report_is_detached(self):
        for invalid in (None, True, 1.0, -1, 0):
            with self.assertRaises(ValueError):
                DiscoveryBudget(invalid)
        budget = DiscoveryBudget(2)
        models = {"first": learner("full", capacity=1), "second": learner("exact")}
        for step in range(8):
            commit(models["first"], 1., 1.)
            commit(models["second"], 1., 0.)
            budget.discover(models)
            if step < 3:
                self.assertFalse(models["first"].expressions)
        report = budget.report()
        self.assertEqual(report["full"]["due"], 1)
        self.assertEqual(report["full"]["last_selected"], 4)
        self.assertEqual(report["exact"]["due"], 0)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        report["full"]["selected"] = 99
        self.assertEqual(budget.report()["full"]["selected"], 1)

    def test_one_slot_cannot_skip_validation_or_starve_a_target(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                budget = DiscoveryBudget(limit)
                models = {i: learner(str(i)) for i in range(4)}
                selected = 0
                for step in range(1, 41):
                    for model in models.values():
                        commit(model, 1., 1.)
                    budget.discover(models)
                    # An accidental repeated notification spends no more work.
                    budget.discover(models)
                    report = budget.report()
                    count = sum(row["selected"] for row in report.values())
                    self.assertLessEqual(count - selected, limit if step % 4 == 0 else 0)
                    selected = count
                    if step == 4:
                        self.assertEqual(selected, limit)
                        self.assertEqual(sum(row["proposed"] for row in report.values()), limit)
                        self.assertFalse(any(m.feedback_count for m in models.values()))
                    if step < 12:
                        self.assertFalse(any(m.active() for m in models.values()))
                    if step == 12:
                        self.assertTrue(models[0].active())
                        self.assertEqual(models[0].feedback_count, 8)
                self.assertTrue(all(m.active() for m in models.values()))
                self.assertTrue(any(r["explored"] for r in report.values()))
                for model in models.values():
                    self.assertEqual(model.serial, report[model.target]["proposed"])
                    self.assertEqual(model.trials, 1)

    def test_rank_by_actual_gain_on_matching_facts_independent_of_units(self):
        budget = DiscoveryBudget(1)
        models = {}
        for name, scale, sign in [("bad", 1e5, -1.), ("good", 1., 1.), ("scaled", 1e3, 1.)]:
            model = models[name] = learner(name)
            expr = ("copy", "x0")
            rule = model._compile(expr)
            model.expressions[rule.rule_id] = expr
            for _ in range(4):
                commit(model, sign * scale, scale)
        budget.discover(models)
        report = budget.report()
        self.assertEqual(report["bad"]["selected"], 0)
        self.assertLess(report["bad"]["progress"], 0.)
        self.assertGreater(report["good"]["progress"], 0.)
        self.assertEqual(report["good"]["priority"], report["scaled"]["priority"])
        self.assertAlmostEqual(report["good"]["residual"], .5)

    def test_remaining_error_prefers_the_less_explained_target(self):
        budget = DiscoveryBudget(1)
        models = [learner("small"), learner("large")]
        for model, estimate in zip(models, (.9, .2)):
            for _ in range(12):
                model.predict((1.,), 0., learn=True)
                model.settle(1.)
            self.assertTrue(model.active())
            for _ in range(4):
                commit(model, estimate, 1.)
        budget.discover(dict(enumerate(models)))
        report = budget.report()
        self.assertLess(report["small"]["residual"], report["large"]["residual"])
        self.assertEqual(report["large"]["selected"], 1)

    def test_spare_capacity_matches_independent_search(self):
        budget = DiscoveryBudget(3)
        limited, direct = learner("limited"), learner("direct")
        for x in (1., 2.) * 12:
            commit(limited, x, x)
            budget.discover({("group", 1): limited})
            direct.predict((x,), 0., learn=True)
            direct.settle(x)
            self.assertEqual(limited.active(), direct.active())
            self.assertEqual(limited.feedback_count, direct.feedback_count)
            self.assertEqual(limited.expressions, direct.expressions)
