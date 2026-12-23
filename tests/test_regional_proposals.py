"""A repair can direct discovery, never bypass evidence or spend an extra slot."""
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import AdaptiveProposalConfig, ResidualRuleSearch
from core.arch.discovery_budget import spare_trials
from core.arch.regional_proposals import find_region
from core.arch.rule_budget import MAX_RULE_STEPS
from core.arch.world_rules import WorldRuleBank


def learner(window=16, width=3, depth=1, **config):
    model = ResidualRuleSearch(window=window, width=width, interval=window, trials=3,
                               capacity=12, confirmations=2,
                               proposal_config=AdaptiveProposalConfig(regional=True, **config))
    term = "x0"
    for _ in range(depth):
        term = ("copy", term)
    parent = model._compile(term)
    model.expressions[parent.rule_id] = term
    parent.status = "active"
    model.recent[parent.rule_id].append(1.)
    return model, parent


def feed(model, values=(False, True), *, offset=.67, every=2):
    for i in range(model.window):
        weak = i % every == 1
        model.predict((1., values[weak]), 0., learn=True)
        model.settle(1. + offset * weak)


class RegionalProposals(unittest.TestCase):
    def test_only_future_windows_can_authorize_the_pinned_repair(self):
        for values in ((False, True), ("ok", "weak"), (1., -1.)):
            with self.subTest(values=values):
                model, parent = learner()
                model.loss = numeric_loss
                feed(model, values)
                trial, = [r for r in model.library.macro_rules() if r.status == "candidate"]
                self.assertIn((parent.rule_id, parent.version),
                              [(s.rule_id, s.version) for s in trial.steps])
                self.assertEqual(model.library.evidence_for(trial.rule_id).tries, 0)
                self.assertEqual(trial.metadata["regional"]["support"], 8)
                feed(model, values)
                self.assertEqual(trial.status, "candidate")
                self.assertEqual(model.predict((1., values[1]), 0.), 1.)
                before = pickle.dumps(model)
                self.assertTrue(model.discovery_due())
                model.predict((1., values[0]), 0.)
                self.assertEqual(pickle.dumps(model), before)
                feed(model, values)
                self.assertEqual(trial.status, "active")
                self.assertEqual(parent.status, "active")
                self.assertEqual(model.library.evidence_for(parent.rule_id).tries, 48)
                self.assertEqual(model.proposal_stats, dict(regional=3, regional_proposed=1,
                                                           regional_covered=2, regional_validated=1))
                self.assertEqual(model.predict((3., values[0]), 0.), 3.)
                self.assertAlmostEqual(model.predict((3., values[1]), 0.), 3.67)

    def test_minority_overrides_deferral_and_keeps_its_budget(self):
        model, _ = learner(window=32)
        feed(model, every=4)
        self.assertEqual(replace(model.proposal_config, regional=False).assess(model), "defer")
        self.assertEqual(model.proposal_config.assess(model), "regional")
        other, _ = learner()
        feed(other, every=100)
        self.assertTrue(other.search_opportunity())
        self.assertEqual(spare_trials([model, other]), set())
        strong, _ = learner()
        feed(strong, offset=.01)
        self.assertTrue(strong.defer_proposals())
        self.assertEqual(spare_trials([strong, model]), set())

    def test_low_local_credit_matters_even_when_both_sides_pass_the_loss_check(self):
        model, _ = learner(window=32)
        for i in range(32):
            weak = bool(i % 2)
            model.predict((1., weak), float(i % 4 == 1), learn=True)
            model.settle(1.2 if weak else 1.)
        rows = list(model.history)[1::2]
        self.assertLess(sum(r.error for r in rows), .1 * sum(r.baseline_loss for r in rows))
        self.assertEqual(sum(r.error < r.baseline_loss for r in rows), len(rows) // 2)
        self.assertEqual(model.proposal_stats["regional_proposed"], 1)

    def test_symbolic_targets_can_reuse_a_visible_operand(self):
        model, _ = learner()
        for i in range(48):
            turn = bool(i % 2)
            model.predict(("hold", turn, "turn"), "idle", learn=True)
            model.settle("turn" if turn else "hold")
        self.assertEqual(model.proposal_stats["regional_validated"], 1)
        self.assertEqual(model.predict(("go", False, "back"), "idle"), "go")
        self.assertEqual(model.predict(("go", True, "back"), "idle"), "back")

    def test_conditions_must_repeat_on_the_same_version_with_enough_support(self):
        model, _ = learner()
        with patch.object(model, "_search"):
            feed(model, every=4)
            self.assertIsNone(model.regional_plan)
            for i in range(16):
                model.predict((1., bool(i % 2)), 0., learn=True)
                model.settle(1.67 if bool(i % 2) == (i < 8) else 1.)
            self.assertIsNone(model.regional_plan)
            feed(model)
            self.assertIsNotNone(find_region(model))
            model.history[0] = replace(model.history[0], issued_by=None)
            self.assertIsNone(find_region(model))
            self.assertEqual(model.proposal_config.assess(model), "insufficient")

    def test_refit_during_validation_cannot_promote_the_trial(self):
        model, _ = learner()
        feed(model)
        trial, = [r for r in model.library.macro_rules() if r.status == "candidate"]
        feed(model)
        model.archive.revision += 1
        feed(model)
        self.assertEqual(trial.status, "retired")
        self.assertEqual(model.proposal_stats["regional_validated"], 0)
        self.assertEqual(model.proposal_stats["regional_proposed"], 1)
        self.assertEqual(model.proposal_stats["regional_fallback"], 1)

    def test_pending_prediction_cannot_be_relabelled_by_refitting(self):
        bank = WorldRuleBank(1, proposal_config=AdaptiveProposalConfig(regional=True))
        model, = bank.learners
        bank.apply(np.array([[1.]]), [0], np.zeros((1, 1)), learn=True)
        revision = model.archive.revision
        with self.assertRaisesRegex(RuntimeError, "pending"):
            bank.refit()
        bank.settle([1.])
        bank.refit()
        self.assertEqual(model.archive.revision, revision + 1)

    def test_cut_must_match_execution_even_for_rounded_integer_thresholds(self):
        model, _ = learner()
        with patch.object(model, "_search") as full:
            feed(model, (2**53 + 1, 2**53 + 2))
            full.assert_called_once()
        self.assertIsNone(model.regional_plan)

    def test_pending_trial_stops_suppressing_search_if_region_changes(self):
        model, _ = learner()
        feed(model)
        feed(model, offset=1.5)
        self.assertEqual(model.proposal_stats["regional_proposed"], 2)
        self.assertEqual(model.proposal_stats["regional_covered"], 0)
        self.assertEqual(model.proposal_stats["searched"], 0)

    def test_periodic_full_review_and_expanded_step_limit(self):
        for cfg in (dict(review_every=1), dict(depth=MAX_RULE_STEPS)):
            model, _ = learner(**cfg)
            with patch.object(model, "_search") as full:
                feed(model)
                full.assert_called_once()
            self.assertEqual(model.proposal_stats["regional_proposed"], 0)
            self.assertEqual(model.proposal_stats["regional_fallback"], int("depth" in cfg))

    def test_rotation_does_not_lose_a_column_to_periodic_review(self):
        model, _ = learner(width=1, review_every=2)
        with patch.object(model, "_search"):
            feed(model)
            feed(model)
            self.assertEqual(model.proposal_stats["searched"], 2)
            feed(model)
            self.assertEqual(model.regional_plan.predicate, "x1")
            self.assertEqual(model.proposal_stats["regional_proposed"], 1)

    def test_redundant_condition_returns_control_to_ordinary_search(self):
        model, _ = learner()
        for i in range(48):
            value = 1. + i % 2
            model.predict((1., value), 0., learn=True)
            model.settle(value)
        self.assertGreater(model.proposal_stats["regional_fallback"], 0)
        self.assertEqual(model.proposal_stats["regional_proposed"], 0)
        self.assertEqual(model.predict((1., 2.), 0.), 2.)

    def test_stable_predictions_need_no_cuts_and_old_snapshots_still_load(self):
        model, _ = learner()
        with patch("core.arch.regional_proposals._splits", side_effect=AssertionError):
            feed(model, offset=.01)
        self.assertEqual(model.proposal_stats, dict(deferred=1))
        del model.regional_plan
        self.assertIsNone(pickle.loads(pickle.dumps(model)).regional_plan)
        with self.assertRaises(ValueError):
            AdaptiveProposalConfig(regional=1)


def numeric_loss(value, actual):
    return (value - actual) ** 2
