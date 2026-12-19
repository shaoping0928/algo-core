"""Only an observed trigger can support or refute a one-sided done rule."""
from dataclasses import replace
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch.event_rules import _Rule, _Test, _feature_names, _features
from core.arch.event_scope import EventScope, high_guard


_NAMES = _feature_names(1)
_RULE = _Rule(.1, _Test(1, .5, True), (.1, .9), False, (_Test(0, .3, True),), (.1, .8))


def features(value):
    return _features(np.zeros(1), np.array([value]), [0], [0])


def settle(scope, episode, step, prediction, actual, done):
    scope.issue(episode, step, None if prediction is None else features(prediction))
    frame = SimpleNamespace(episode=episode, step=step, done=done)
    scope.observe(frame, features(actual))


class EventScopeTests(unittest.TestCase):
    def test_high_side_is_independent_of_refinement_and_includes_half(self):
        self.assertIsNone(high_guard(_Rule(.8)))
        self.assertIsNone(high_guard(replace(_RULE, rates=(.49, .1))))
        self.assertIsNone(high_guard(replace(_RULE, root=_Test(1, np.nan, True))))
        for above, high in product((True, False), repeat=2):
            rates = (.1, .5) if high else (.5, .1)
            rule = replace(_RULE, root=_Test(1, .5, above), side=not high, rates=rates)
            guard = high_guard(rule)
            for value in (-1., .5, .6):
                x = features(value)
                self.assertEqual(guard.match(x), rule.read(x)[0] == .5)
            self.assertEqual(rule.root.above, above)
        self.assertFalse(high_guard(replace(_RULE, rates=(.5, .5))).above)

    def test_coverage_and_forecast_error_are_independent_even_without_a_forecast(self):
        scope = EventScope()
        scope.fit(1, 5, _NAMES, _RULE)
        # A terminal outside the cut can coincide with a predicted trigger.
        # An unknown forecast can still yield a factual counterexample.
        cases = product((0, 1, None), (0, 1), (False, True))
        for i, (prediction, actual, done) in enumerate(cases):
            settle(scope, 6+i, 0, prediction, actual, done)
        row, = scope.report()["versions"]
        self.assertEqual(row["counts"], dict(
            n=12, no_forecast=4, predicted=4, predicted_terminal=2, predicted_continued=2,
            actual=6, confirmed=3, counterexamples=3, outside_terminal=3,
            predicted_only=2, actual_only=2))
        self.assertEqual(row["episodes"], row["counts"])
        self.assertEqual(row["examples"]["counterexamples"]["episode"], 8)
        self.assertEqual(row["examples"]["outside_terminal"]["episode"], 7)
        self.assertIsNone(row["examples"]["no_forecast"]["predicted"])

    def test_seal_forecast_and_count_each_episode_once_per_outcome(self):
        scope = EventScope()
        scope.fit(1, 0, _NAMES, replace(_RULE, rates=(.75, .1)))
        x = features(.7)
        scope.issue(1, 0, x)
        x[:] = features(.5)
        frame = SimpleNamespace(episode=1, step=0, done=False)
        self.assertTrue(scope.observe(frame, x))
        self.assertFalse(scope.observe(frame, x))
        settle(scope, 1, 1, .5, .5, False)
        settle(scope, 1, 2, .5, .5, True)
        row, = scope.report()["versions"]
        self.assertEqual(row["condition"], "arrival.x0 <= 0.5")
        self.assertFalse(row["side"])
        self.assertEqual(row["rate"], .75)
        self.assertEqual(row["counts"]["actual"], 3)
        self.assertEqual(row["counts"]["counterexamples"], 2)
        self.assertEqual(row["episodes"]["counterexamples"], 1)
        self.assertEqual(row["examples"]["actual_only"]["predicted_value"], .7)
        self.assertEqual(row["examples"]["actual_only"]["actual_value"], .5)

    def test_pin_first_eligible_cut_and_track_same_source_across_versions(self):
        scope = EventScope(capacity=2)
        scope.issue(0, 0, None)
        scope.observe(SimpleNamespace(episode=0, step=0, done=True), None)
        self.assertFalse(scope.fit(1, 0, _NAMES, _Rule(.8)))
        self.assertFalse(scope.fit(2, 1, _NAMES, replace(_RULE, rates=(.1, .3))))
        for version, threshold in enumerate((.5, .6, .7, .8, .8), 3):
            rule = replace(_RULE, root=_Test(1, threshold, True))
            self.assertTrue(scope.fit(version, version-1, _NAMES, rule))
            self.assertFalse(scope.fit(version, version-1, _NAMES, rule))
            settle(scope, version, 0, .65, .65, True)
        result = scope.report()
        self.assertEqual(result["expired"], 2)
        self.assertFalse(result["control"])
        self.assertEqual([(r["version"], r["threshold"], r["counts"]["confirmed"],
                           r["counts"]["outside_terminal"]) for r in result["versions"]],
                         [(3, .5, 5, 0), (6, .8, 0, 2), (7, .8, 0, 1)])

    def test_frozen_view_resets_addresses_and_evidence_without_writeback(self):
        scope = EventScope()
        scope.fit(2, 5, _NAMES, _RULE)
        settle(scope, 6, 0, 1, 1, False)
        before = scope.report()
        view = scope.frozen()
        self.assertTrue(view.report()["frozen"])
        with self.assertRaises(RuntimeError):
            view.fit(3, 7, _NAMES, _RULE)
        settle(view, np.int64(0), np.int64(0), 1, 1, np.bool_(True))
        report = view.report()
        row, = report["versions"]
        self.assertEqual(row["through"], 5)
        self.assertEqual(row["counts"]["confirmed"], 1)
        self.assertEqual(row["counts"]["counterexamples"], 0)
        self.assertNotIn("counterexamples", row["examples"])
        json.dumps(report, allow_nan=False)
        row["examples"]["confirmed"]["episode"] = 12
        self.assertEqual(view.report()["versions"][0]["examples"]["confirmed"]["episode"], 0)
        self.assertEqual(scope.report(), before)

    def test_cancel_or_mismatched_input_cannot_create_evidence(self):
        scope = EventScope()
        scope.fit(1, 3, _NAMES, _RULE)
        before = scope.report()
        with self.assertRaises(ValueError):
            scope.issue(3, 1, features(1))
        scope.issue(4, 0, features(1))
        with self.assertRaises(RuntimeError):
            scope.issue(4, 0, None)
        with self.assertRaises(RuntimeError):
            scope.fit(2, 4, _NAMES, _RULE)
        scope.cancel()
        frame = SimpleNamespace(episode=4, step=0, done=True)
        with self.assertRaises(RuntimeError):
            scope.observe(frame, features(1))
        scope.issue(4, 1, None)
        with self.assertRaises(ValueError):
            scope.observe(frame, features(1))
        scope.issue(4, 0, None)
        with self.assertRaises(ValueError):
            scope.observe(frame, features(np.nan))
        self.assertEqual(scope.report(), before)
        settle(scope, 4, 0, None, 1, True)
        self.assertEqual(scope.report()["versions"][0]["counts"]["confirmed"], 1)
