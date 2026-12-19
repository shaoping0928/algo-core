"""Discovery uses historical outcomes, execution uses only the supplied row."""
from dataclasses import FrozenInstanceError
from itertools import product
import unittest

import numpy as np

from core.arch.event_relations import EventRelations
from core.arch.event_rules import _feature_names, _features, _splits


def coordinates():
    return np.array(list(product(range(-3, 4), repeat=2)), dtype=float)


def features(arrival, before=None):
    if before is None:
        before = np.zeros_like(arrival)
    action = np.zeros((len(arrival), 1))
    return _features(before, arrival, action, action)


class EventRelationTests(unittest.TestCase):
    def test_raw_coordinates_reveal_an_offset_after_permutations(self):
        points = coordinates()
        rng = np.random.default_rng(43)
        values = np.column_stack((points, rng.normal(size=(len(points), 14))))
        for sign, op in ((-1, "-"), (1, "+")):
            offset = np.abs(points[:, 0] + sign * points[:, 1])
            done = offset >= 3
            order = rng.permutation(values.shape[1])
            x = features(values[:, order])
            names = _feature_names(len(order))
            # No raw event coordinate or its magnitude separates the labels.
            for t in _splits(x, done):
                self.assertFalse(np.array_equal(t.match(x), done))
                self.assertFalse(np.array_equal(t.match(x), ~done))
            i, j = sorted(np.flatnonzero(order < 2))
            for cols in (np.arange(len(names)), rng.permutation(len(names))):
                data = x[:, cols]
                model = EventRelations.fit([names[k] for k in cols], data, done, max_pairs=1)
                self.assertEqual(model.names[-1], f"abs(arrival.x{i} {op} arrival.x{j})")
                enriched = model.transform(data)
                np.testing.assert_array_equal(enriched[:, :-1], data)
                np.testing.assert_array_equal(enriched[:, -1], offset)
                cut = next(_splits(enriched, done))
                np.testing.assert_array_equal(cut.match(enriched), done)

    def test_aliases_and_constants_do_not_consume_the_budget(self):
        a, b = coordinates().T
        original = np.column_stack((a, np.ones_like(a), -a, a, b, -b))
        # With a zero before state all delta columns repeat arrival columns.
        data = features(original)
        names = _feature_names(original.shape[1])
        model = EventRelations.fit(names, data, np.abs(a - b) >= 3)
        self.assertEqual(model.names[len(names):], ("abs(arrival.x0 - arrival.x4)",
                                                    "abs(arrival.x0 + arrival.x4)"))
        np.testing.assert_array_equal(model.transform(data)[:, -2:],
                                      np.column_stack((np.abs(a - b), np.abs(a + b))))

    def test_zero_marginal_gain_can_still_explain_a_conditional_event(self):
        a, b, c = np.array(list(product((-1., 1.), repeat=3))).T
        done = (a != b) ^ (c > 0)
        x = features(np.column_stack((a, b, c)))
        model = EventRelations.fit(_feature_names(3), x, done)
        j = model.names.index("abs(arrival.x0 - arrival.x1)")
        apart = model.transform(x)[:, j] > 0.
        self.assertEqual(done[apart].mean(), done[~apart].mean())
        np.testing.assert_array_equal(apart ^ (c > 0), done)

    def test_each_source_competes_on_the_supplied_slice(self):
        rng = np.random.default_rng(31)
        before, arrival = rng.normal(size=(2, 200, 4))
        x = features(arrival, before)
        names = _feature_names(4)
        for source, values in (("before", before), ("delta", arrival - before)):
            offset = np.abs(values[:, 1] - values[:, 3])
            model = EventRelations.fit(names, x[:150], offset[:150] > 1., max_pairs=1)
            self.assertEqual(model.names[-1], f"abs({source}.x1 - {source}.x3)")
            np.testing.assert_allclose(model.transform(x[150:])[:, -1], offset[150:])

    def test_frozen_mapping_uses_forecasts_without_retaining_training_data(self):
        points = coordinates()
        names = _feature_names(2)
        x = features(points)
        done = np.abs(points[:, 0] - points[:, 1]) >= 3
        model = EventRelations.fit(names, x, done, max_pairs=1)
        done[:] = np.abs(points[:, 0] + points[:, 1]) >= 3
        other = EventRelations.fit(names, x, done, max_pairs=1)
        self.assertNotEqual(model.names[-1], other.names[-1])
        names.clear()
        x.fill(0.)
        done.fill(False)
        forecast = features(np.array([[7., 6.], [-7., 6.]]))
        np.testing.assert_array_equal(model.transform(forecast)[:, -1], [1., 13.])
        np.testing.assert_array_equal(other.transform(forecast)[:, -1], [13., 1.])
        np.testing.assert_array_equal(model.transform(forecast[0]), model.transform(forecast)[0])
        self.assertEqual(model.transform(forecast[:0]).shape, (0, len(model.names)))
        with self.assertRaises(FrozenInstanceError):
            model.terms = ()

    def test_wide_input_can_select_late_columns_within_budget(self):
        rng = np.random.default_rng(8)
        points = rng.uniform(-1., 1., size=(128, 96))
        done = np.arange(len(points)) % 2
        # The two marginals overlap. Only their difference separates all rows.
        points[:, -2] = points[:, -1] + done
        points[:, -1] -= done
        x = features(points)
        names = _feature_names(points.shape[1])
        model = EventRelations.fit(names, x, done, max_pairs=5)
        self.assertEqual(len(model.names), len(names) + 5)
        self.assertEqual(model.names[len(names)], "abs(arrival.x94 - arrival.x95)")
        self.assertEqual(model, EventRelations.fit(names, x, done, max_pairs=5))

    def test_empty_constant_and_zero_budget_are_identity_maps(self):
        names = _feature_names(2)
        x = features(coordinates())
        y = np.arange(len(x)) % 2
        for data, done, limit in ((x[:0], y[:0], 24), (x, y, 0), (x, y * 0, 24),
                                  (x[:1], y[:1], 24), (np.ones_like(x), y, 24)):
            model = EventRelations.fit(names, data, done, max_pairs=limit)
            self.assertEqual(model.names, tuple(names))
            np.testing.assert_array_equal(model.transform(x), x)

    def test_invalid_data_and_incompatible_forecasts_are_rejected(self):
        names = _feature_names(2)
        x = features(coordinates())
        y = np.arange(len(x)) % 2
        for limit in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                EventRelations.fit(names, x, y, max_pairs=limit)
        for data, done in ((x, y[:-1]), (x[:, 1:], y), (x, 2 * y), (x * np.nan, y)):
            with self.assertRaises(ValueError):
                EventRelations.fit(names, data, done)
        model = EventRelations.fit(names, x, y)
        for data in (x[:, 1:], x[0, :-1], x[None], x * np.nan):
            with self.assertRaises(ValueError):
                model.transform(data)
