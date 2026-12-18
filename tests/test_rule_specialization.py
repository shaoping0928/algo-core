"""A failed prediction can suggest a condition but cannot authorize it."""
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_specialization import _guard
from core.arch.world_rules import WorldRuleBank


def learner():
    return ResidualRuleSearch(window=8, interval=16, trials=3, confirmations=3,
                              context_selection=True, specialize=True)


def train(model, steps, *, mode=None, cues=(2.3, -2.8)):
    for _ in range(steps):
        t = model.clock
        side = t % 2 if mode is None else mode
        x = .85 + .07*((t//2) % 4)
        model.predict((x, cues[side]), 10., learn=True)
        model.settle(10. + (x if t < 16 or side else 0.))


def repairs(model):
    return [r for r in model.library.macro_rules() if "specialization" in r.metadata]


class SpecializationTests(unittest.TestCase):
    def test_reserved_trial_respects_capacity_and_keeps_the_ordinary_proposal(self):
        first = []
        for capacity in (1, 2):
            model = ResidualRuleSearch(window=8, interval=16, trials=2, confirmations=3,
                                       specialize=True, capacity=capacity)
            train(model, 32)
            proposals = [e for e in model.events if e["step"] == 32 and e["action"] == "propose"]
            self.assertEqual(len(proposals), capacity)
            self.assertNotIn("specialization", proposals[0])
            self.assertEqual(len(repairs(model)), capacity - 1)
            first.append(proposals[0]["expression"])
        self.assertEqual(first[0], first[1])

    def test_no_guard_search_or_displacement_when_ordinary_trials_fill_budget(self):
        model = learner()
        model.trials = 1
        ordinary = ResidualRuleSearch(window=8, interval=16, trials=1, confirmations=3,
                                      context_selection=True)
        train(ordinary, 32)
        with patch.object(model.specialization, "proposals", side_effect=AssertionError), \
                patch.object(model.specialization, "remember",
                             wraps=model.specialization.remember) as rejected:
            train(model, 32)
            rejected.assert_called()
        self.assertEqual(model.events, ordinary.events)
        self.assertFalse(model.specialization.rejected)

    def test_fresh_rule_after_rejection_then_two_disjoint_windows(self):
        model = learner()
        train(model, 16)
        parent = next(r for r in model.library.macro_rules()
                      if r.metadata["expression"] == "add(baseline,x0)")
        train(model, 16)
        self.assertEqual(parent.status, "retired")
        child, = repairs(model)
        self.assertEqual(child.status, "candidate")
        self.assertEqual(tuple(child.metadata["specialization"]["source"]),
                         (parent.rule_id, parent.version))
        self.assertNotEqual(child.rule_id, parent.rule_id)
        self.assertEqual(model.library.evidence_for(child.rule_id).tries, 0)
        self.assertLessEqual(sum(e["action"] == "propose" and e["step"] == 32
                                 for e in model.events), model.trials)
        train(model, 15)
        self.assertFalse(model.active())
        self.assertEqual(model.predict((2., -3.), 7.), 7.)
        train(model, 1)
        self.assertEqual(child.status, "active")
        self.assertEqual(model.library.evidence_for(child.rule_id).tries, 16)
        state = pickle.dumps(model)
        self.assertEqual(model.predict((2., -3.), 7.), 9.)
        self.assertEqual(model.predict((2., 3.), 7.), 7.)
        self.assertEqual(pickle.dumps(model), state)

    def test_no_guard_can_pass_a_reversal_or_a_neutral_side(self):
        features = {"x0": [False, True] * 8}
        for gains in ([-1., 1.] * 4 + [1., -1.] * 4, [0., 1.] * 8, [1., 1.] * 8):
            self.assertIsNone(_guard(features, gains, 2))
        score, guard, left = _guard(features, [-2., 1.] * 8, 2)
        self.assertEqual((score, guard, left), (.5, "x0", True))
        # Categorical guards are issued as literal comparisons.
        score, guard, left = _guard({"x0": ["a", "b"] * 8}, [-2., 1.] * 8, 2)
        self.assertEqual((score, guard, left), (.5, ("eq", "x0", '$"a"'), False))

    def test_missing_counterpart_suspends_a_promising_condition(self):
        model = learner()
        train(model, 32)
        child, = repairs(model)
        train(model, 8)
        train(model, 8, mode=1)
        self.assertEqual(child.status, "retired")
        self.assertNotIn(child.metadata["expression"], model.active())

    def test_refit_breaks_discovery_and_confirmation_windows(self):
        for cut in (24, 40):
            with self.subTest(cut=cut):
                model = learner()
                train(model, cut)
                pending = repairs(model)
                model.specialization.refit()
                train(model, 8)
                if cut == 24:
                    self.assertFalse(repairs(model))
                else:
                    self.assertEqual(len(pending), 1)
                    self.assertEqual(pending[0].status, "retired")

    def test_cancel_and_frozen_forecast_cannot_advance_specialization(self):
        bank = WorldRuleBank(1, specialize=True, review=True)
        model, = bank.learners
        x = np.array([[1., 2.]])
        bank.apply(x, [0], np.array([[3.]]), learn=True)
        bank.cancel()
        bank.apply(x, [0], np.array([[3.]]))
        self.assertFalse(model.specialization.rows)
        bank.apply(x, [0], np.array([[3.]]), learn=True)
        bank.settle([4.])
        self.assertEqual(len(model.specialization.rows), 1)
        bank.refit()
        self.assertFalse(model.specialization.rows)
        self.assertEqual(model.specialization.revision, 1)

    def test_repaired_forecast_stays_in_shadow_and_reports_a_detached_origin(self):
        bank = WorldRuleBank(1, specialize=True)
        model = learner()
        bank.learners = (model,)
        train(model, 48)
        before = np.array([[10.]])
        for learn in (False, True):
            bank.apply(np.array([[1.]]), [-2.8], before, learn=learn)
            self.assertEqual(before[0, 0], 10.)
        record = bank.settle([11.])["selected"][0]
        self.assertFalse(record["applied"])
        self.assertEqual(record["prediction"], 11.)
        self.assertEqual(record, json.loads(json.dumps(record)))
        source = record["specialization"]["source"]
        rule = model.library.get_rule(record["rule_id"])
        self.assertEqual(tuple(source), rule.metadata["specialization"]["source"])
        source[0] = "changed"
        self.assertNotEqual(tuple(source), rule.metadata["specialization"]["source"])
