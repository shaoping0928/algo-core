import unittest

import numpy as np

from multiscale_stage_model import StageActionForecast, StageGoalScorer
from sibling_value import FeatureValueRewriter, SiblingValueField


def _record(parent, child, feature, outcome, count):
    return {
        "parent": parent,
        "child": child,
        "features": np.repeat(np.asarray(feature, dtype=float)[None, :], count, axis=0),
        "outcomes": np.full(count, outcome, dtype=float),
    }


def _field():
    train = [
        _record(1, 0, [1.0, 0.0], 1.0, 12),
        _record(1, 1, [0.0, 1.0], 0.0, 12),
        _record(2, 2, [1.0, 0.0], 1.0, 12),
    ]
    held_out = [
        _record(1, 0, [1.0, 0.0], 1.0, 12),
        _record(1, 1, [0.0, 1.0], 0.0, 12),
        _record(2, 2, [1.0, 0.0], 1.0, 12),
    ]
    decisions = [{
        "parent": 1,
        "features": np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        "local": np.asarray([0.0, 0.2]),
        "outcomes": np.asarray([1.0, 0.0]),
    }]
    return SiblingValueField(min_count=8).fit(train, held_out, decisions)


class SiblingValueFieldTests(unittest.TestCase):
    def test_separated_siblings_raise_the_better_arrival(self):
        field = _field()
        self.assertTrue(field.allows(1))
        self.assertFalse(field.allows(2))
        values = field.values(1, np.asarray([[1.0, 0.0], [0.0, 1.0]]))
        self.assertGreater(values[0], 0.0)
        self.assertLess(values[1], 0.0)

    def test_identical_outcomes_and_single_children_stay_silent(self):
        train = [
            _record(3, 0, [1.0, 0.0], 0.5, 12),
            _record(3, 1, [0.0, 1.0], 0.5, 12),
        ]
        held_out = [
            _record(3, 0, [1.0, 0.0], 0.5, 12),
            _record(3, 1, [0.0, 1.0], 0.5, 12),
        ]
        decisions = [{
            "parent": 3,
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0]]),
            "local": np.asarray([0.0, 0.2]),
            "outcomes": np.asarray([1.0, 0.0]),
        }]
        field = SiblingValueField(min_count=8).fit(train, held_out, decisions)
        self.assertFalse(field.allows(3))
        self.assertFalse(_field().allows(2))

    def test_unchanged_ranking_does_not_apply(self):
        updated, info = _field().apply(1, [0.0, 10.0], np.asarray([[1.0, 0.0], [0.0, 1.0]]))
        self.assertFalse(info["active"])
        np.testing.assert_allclose(updated, [0.0, 10.0])

    def test_changed_ranking_is_applied(self):
        updated, info = _field().apply(1, [0.0, 0.2], np.asarray([[1.0, 0.0], [0.0, 1.0]]))
        self.assertTrue(info["active"])
        self.assertEqual(info["local_choice"], 1)
        self.assertEqual(info["rewritten_choice"], 0)
        self.assertGreater(updated[0], updated[1])

    def test_worse_held_out_choice_discards_the_direction(self):
        train = [
            _record(1, 0, [1.0, 0.0], 1.0, 12),
            _record(1, 1, [0.0, 1.0], 0.0, 12),
        ]
        held_out = [
            _record(1, 0, [1.0, 0.0], 1.0, 12),
            _record(1, 1, [0.0, 1.0], 0.0, 12),
        ]
        decisions = [{
            "parent": 1,
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0]]),
            "local": np.asarray([0.0, 0.2]),
            "outcomes": np.asarray([0.0, 1.0]),
        }]
        field = SiblingValueField(min_count=8).fit(train, held_out, decisions)
        self.assertFalse(field.allows(1))

    def test_rewriter_leaves_scores_untouched_when_inactive(self):
        field = _field()
        rewriter = FeatureValueRewriter(
            field,
            lambda history, symbols: np.asarray([[1.0, 0.0], [0.0, 1.0]]),
            lambda history: None,
        )
        scores = {4: 0.2, 5: 0.8}
        rewritten, info = rewriter.rewrite_scores([], scores)
        self.assertFalse(info["active"])
        self.assertEqual(rewritten, scores)

    def test_goal_scorer_rewrites_only_an_allowed_parent(self):
        counts = np.asarray([[1, 40], [1, 1]], dtype=np.int64)
        forecast = StageActionForecast(counts, np.asarray([0, 1]), np.zeros((2, 1, 2)))
        scorer = StageGoalScorer(forecast, (1.0,), value_field=_field())
        features = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        updated, info = scorer.rewrite(0, [0.0, 0.2], features, steps=0)
        self.assertEqual(info["goal"], 1)
        self.assertTrue(info["active"])
        self.assertGreater(updated[0], updated[1])
        silent, silent_info = StageGoalScorer(forecast, (1.0,)).rewrite(0, [0.0, 0.2], features, steps=0)
        self.assertFalse(silent_info["active"])
        np.testing.assert_allclose(silent, [0.0, 0.2])


if __name__ == "__main__":
    unittest.main()
