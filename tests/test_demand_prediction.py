"""Refine only a field that changes an answer, independently of raw distance."""
import operator
import pickle
import unittest
from unittest.mock import Mock

from core.arch import DemandPredictor, OutcomeQuery, ResidualRuleSearch


def negative(x):
    return x < 0


def positive(x):
    return x > 0


def ab(x):
    return "same" if x in ("a", "b") else "other"


SIGN = OutcomeQuery("positive", ("x",), positive)


class DemandPredictionTests(unittest.TestCase):
    def test_same_raw_disagreement_matters_for_only_one_threshold(self):
        estimates = dict(position={"A": -.52, "B": -.48}, speed={"C": .1})
        left = OutcomeQuery("left", ("position",), lambda x: x < -.4)
        close = OutcomeQuery("close", ("position",), lambda x: x < -.5)
        moving = OutcomeQuery("moving", ("speed",), positive)
        fine = dict(position=Mock(return_value={"extra": -.505}), speed=Mock())
        p = DemandPredictor([left, moving])
        self.assertEqual(p.predict(estimates, refine=fine).answers, {"left": True, "moving": True})
        fine["position"].assert_not_called()
        p = DemandPredictor([left, close, moving])
        partial = p.predict(estimates, refine=fine, budget=0)
        self.assertEqual(partial.answers, dict(left=True, close=None, moving=True))
        self.assertEqual(partial.possible["close"], (True, False))
        self.assertEqual(partial.influences["close"], ("position",))
        fine["position"].assert_not_called()
        result = p.predict(estimates, refine=fine, learn=True)
        self.assertEqual(result.refined, ("position",))
        fine["position"].assert_called_once()
        fine["speed"].assert_not_called()
        self.assertEqual(result.answers, dict(left=True, close=True, moving=True))
        fb = p.settle(dict(position=-.51, speed=.2))
        self.assertEqual(fb.correct, dict(left=True, close=True, moving=True))
        self.assertEqual(fb.changed["coarse", "position", "A"], ())
        self.assertEqual(fb.changed["coarse", "position", "B"], ("close",))
        self.assertAlmostEqual(fb.errors["coarse", "position", "B"], .03**2)
        self.assertAlmostEqual(fb.errors["fine", "position", "extra"], .005**2)

    def test_joint_dependency_is_rechecked_after_each_refinement(self):
        both = OutcomeQuery("both", ("a", "b"), operator.and_)
        p = DemandPredictor([both])
        raw = {"a": {0: False, 1: True}, "b": {0: False, 1: True}}
        expensive = Mock(side_effect=AssertionError("b is now immaterial"))
        report = p.predict(raw, refine={"a": {"high": False}, "b": expensive})
        self.assertEqual(report.influences["both"], ("a", "b"))
        self.assertEqual(report.refined, ("a",))
        self.assertIs(report.answers["both"], False)
        expensive.assert_not_called()

    def test_joint_combinations_include_crossed_hypotheses(self):
        p = DemandPredictor([OutcomeQuery("equal", ("a", "b"), operator.eq)])
        raw = {"a": {0: 0, 1: 1}, "b": {0: 0, 1: 1}}
        r = p.predict(raw)
        self.assertIsNone(r.answers["equal"])
        self.assertEqual(r.influences["equal"], ("a", "b"))
        r = p.predict(raw, refine={"a": {0: 0}, "b": {1: 1}})
        self.assertIs(r.answers["equal"], False)

    def test_shared_source_is_opened_once_and_extra_information_can_revise_consensus(self):
        p = DemandPredictor([SIGN, OutcomeQuery("large", ("x",), lambda x: x > 2)])
        coarse = Mock(return_value={"a": 1., "b": 3.})
        fine = Mock(return_value={"accurate": -1.})
        r = p.predict({"x": coarse}, refine={"x": fine})
        coarse.assert_called_once()
        fine.assert_called_once()
        self.assertEqual(r.initial, dict(positive=(True,), large=(False, True)))
        self.assertEqual(r.answers, dict(positive=False, large=False))

    def test_single_budget_goes_to_the_field_changing_more_answers(self):
        p = DemandPredictor([OutcomeQuery("z", ("z",), negative), SIGN,
                             OutcomeQuery("negative", ("x",), negative)])
        coarse = dict(z={1: -1., 2: 1.}, x={3: -1., 4: 1.})
        result = p.predict(coarse, refine=dict(x={1: 1.}, z={2: -1.}), budget=1)
        self.assertEqual(result.refined, ("x",))
        self.assertEqual(result.answers, dict(z=None, positive=True, negative=False))

    def test_equal_demand_uses_historical_consequences_not_raw_error_size(self):
        p = DemandPredictor([SIGN, OutcomeQuery("other", ("y",), negative)])
        p.predict(dict(x={"a": 1000.}, y={"b": -.001}), learn=True)
        fb = p.settle(dict(x=1., y=.001))
        self.assertEqual(fb.changed["coarse", "x", "a"], ())
        self.assertEqual(fb.changed["coarse", "y", "b"], ("other",))
        raw = dict(x={0: 1., 1: -1.}, y={0: .001, 1: -.001})
        result = p.predict(raw, refine=dict(x={0: 1.}, y={0: .005}), budget=1)
        self.assertEqual(result.refined, ("y",))

    def test_missing_inputs_limits_and_remaining_disagreement_stay_unresolved(self):
        both = OutcomeQuery("both", ("x", "y"), operator.eq)
        p = DemandPredictor([SIGN, both], max_combinations=3)
        ambiguous = {0: -1, 1: 1}
        r = p.predict(dict(x=ambiguous, y=ambiguous))
        self.assertEqual(r.blocked, dict(positive="disagreement", both="limit"))
        r = p.predict(dict(x=ambiguous), refine=dict(x=ambiguous, y={}))
        self.assertEqual(r.blocked, dict(positive="disagreement", both="missing"))
        r = p.predict(dict(x={}), refine=dict(x={0: 2}, y={1: 2}))
        self.assertTrue(all(r.answers.values()))
        r = p.predict(dict(x=ambiguous), refine=dict(x={}))
        self.assertEqual(r.possible["positive"], (False, True))

    def test_learned_direct_answer_skips_providers_and_a_counterexample_reopens_them(self):
        p = DemandPredictor([SIGN], window=8, min_support=2)
        for _ in range(12):
            r = p.predict(dict(x={"r": 1.}), context=("stable",), learn=True)
            self.assertFalse(r.direct)
            p.settle(dict(x=1.))
        unused = Mock(side_effect=AssertionError("no detailed value needed"))
        before = pickle.dumps(p)
        r = p.predict(dict(x=unused), refine=dict(x=unused), context=("stable",))
        self.assertEqual((r.direct, r.opened, r.refined), (("positive",), (), ()))
        self.assertEqual(before, pickle.dumps(p))
        p.predict(dict(x=unused), context=("stable",), learn=True)
        fb = p.settle(dict(x=-1.))
        self.assertFalse(fb.correct["positive"])
        self.assertEqual(fb.changed, {})
        self.assertEqual(p.predict(dict(x={"r": -1.}), context=("stable",)).opened, ("x",))

    def test_no_feedback_leakage_or_partial_updates(self):
        p = DemandPredictor([SIGN, OutcomeQuery("y", ("y",), negative)])
        raw = dict(x={"r": 1.}, y={"s": -1.})
        result = p.predict(raw, context=(2,), learn=True)
        result.answers.clear()
        raw["x"].clear()
        before = pickle.dumps(p)
        with self.assertRaises(RuntimeError):
            p.predict(raw, learn=True)
        for obs in (dict(x=1.), dict(x=1., y=float("nan"))):
            with self.assertRaises(ValueError):
                p.settle(obs)
            self.assertEqual(before, pickle.dumps(p))
        fb = p.settle(dict(x=1., y=-1.))
        self.assertEqual(fb.correct, dict(positive=True, y=True))
        self.assertEqual(fb.errors["coarse", "x", "r"], 0.)
        with self.assertRaises(RuntimeError):
            p.settle(dict(x=1., y=-1.))
        p.predict(raw, learn=True)
        p.cancel()
        self.assertEqual(len(p.history), 1)

    def test_shared_field_already_requested_supersedes_a_shortcut_in_either_order(self):
        large = OutcomeQuery("large", ("x",), lambda x: x > 2.)
        for queries in ([SIGN, large], [large, SIGN]):
            p = DemandPredictor(queries, window=8, min_support=2, validation_blocks=1)
            for i in range(6):
                p.predict({"x": {"a": 1.}}, context=("one",), learn=True)
                p.settle({"x": 1. if i % 2 else 3.})
            self.assertTrue(p.decisions["positive"].predict(("one",)))
            self.assertIsNone(p.decisions["large"].predict(("one",)))
            raw = Mock(return_value={"a": -2., "b": -1.})
            r = p.predict({"x": raw}, context=("one",))
            raw.assert_called_once()
            self.assertFalse(r.direct)
            self.assertEqual(r.answers, {"positive": False, "large": False})

    def test_type_and_symbol_semantics_do_not_depend_on_distance(self):
        p = DemandPredictor([OutcomeQuery("tag", ("x",), ab)])
        r = p.predict(dict(x={0: "a", 1: "b"}))
        self.assertEqual(r.answers["tag"], "same")
        p = DemandPredictor([OutcomeQuery("tag", ("x",), lambda x: x)])
        r = p.predict(dict(x={0: True, 1: 1}))
        self.assertIsNone(r.answers["tag"])
        self.assertEqual(len(r.possible["tag"]), 2)

    def test_raw_rule_alternatives_are_read_only_and_have_no_averaging(self):
        m = ResidualRuleSearch(weighted_predictions=True)
        for i, credit in enumerate((1., 1., 0., 8.)):
            expr = ("copy", "x" + str(i))
            rule = m._compile(expr)
            m.expressions[rule.rule_id] = expr
            if i < 3:
                rule.status = "active"
            m.recent[rule.rule_id].append(credit)
        x = (-.52, -.48, -.7, -.6)
        before = pickle.dumps(m)
        self.assertAlmostEqual(m.predict(x, 0.), -.5)
        options = m.alternatives(x, 0.)
        self.assertEqual(tuple(options.values()), x[:2])
        p = DemandPredictor([OutcomeQuery("near", ("x",), lambda v: v < -.5)])
        self.assertIsNone(p.predict(dict(x=lambda: m.alternatives(x, 0.))).answers["near"])
        self.assertEqual(pickle.dumps(m), before)
