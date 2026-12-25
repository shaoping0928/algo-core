"""Causal observation, paired interventions and shadow learning."""
from dataclasses import replace
import unittest

import numpy as np

from core.self_growing import SelfGrowingRuntime
from core.self_growing.study_value import Future, StudyValue, residual_evidence
from probes.self_growing.study_value import (
    HORIZON, WAIT, _prefix, cases, compare, run,
)


class StudyValueTests(unittest.TestCase):
    def test_memory_uses_only_the_earlier_signed_errors(self):
        # Both histories have identical absolute errors.
        x = [[0., 1.], [1., 1.], [0., 1.], [1., 1.]]
        repeat = residual_evidence(x, [1., -1., 1., -1.])
        reverse = residual_evidence(x, [1., -1., -1., 1.])
        self.assertEqual(repeat.mae, reverse.mae)
        self.assertEqual(repeat.recall_gain, 1.)
        self.assertLess(reverse.recall_gain, 0.)
        self.assertEqual(repeat.distance_pairs, 4)
        self.assertEqual(residual_evidence(x, [0.] * 4).recall_gain, 0.)
        self.assertEqual(residual_evidence(17. + np.array(x) * 8, [1., -1., 1., -1.]), repeat)

    def test_invalid_evidence_and_feedback_are_rejected(self):
        for x, r in (([[1.]], [0.]), ([[1.], [2.]], [0.]), ([[1.], [2.]], [0., np.nan])):
            with self.assertRaises(ValueError):
                residual_evidence(x, r)
        with self.assertRaises(ValueError):
            Future((1.,), -1.)
        model = StudyValue(("evidence",))
        with self.assertRaises(ValueError):
            model.observe_pair((0.,), False, skip=Future((1.,), 0.), study=Future((1., 2.), 0.))
        self.assertEqual((model.value.count, model.gate.count), (0, 0))
        with self.assertRaises(ValueError):
            run(train_start=40, train_count=2, test_start=41, test_count=2)

    def test_large_finite_errors_do_not_poison_the_observer(self):
        r = residual_evidence([[1.], [2.], [1.], [2.]], [1e308, -1e308, -1e308, 1e308])
        self.assertEqual(r.mae, 1e308)
        self.assertAlmostEqual(r.recall_gain, -1. / 3)

    def test_equal_error_but_costly_study_can_be_rejected(self):
        model = StudyValue(("evidence",), window=4)
        for i in range(12):
            useful = bool(i % 2)
            model.observe_pair((float(useful),), True, skip=Future((1.,) * 5, 0.),
                               study=Future((0. if useful else 1.,) * 5, .1))
        low, decline = model.forecast((0.,), True)
        high, accept = model.forecast((1.,), True)
        self.assertFalse(decline)
        self.assertTrue(accept)
        self.assertLess(low, high)
        self.assertEqual((model.value.count, model.gate.count), (12, 12))

    def test_no_eligible_choice_has_no_label(self):
        rt = SelfGrowingRuntime(("u", "v"))
        xs = np.zeros((WAIT + HORIZON, 2))
        self.assertIsNone(compare(rt, xs, np.zeros(len(xs)), shuffle_seed=1))
        self.assertEqual(rt.kernel.fact_clock, 0)
        self.assertFalse(rt.processor.dispatch_counts)

    def test_isolated_rollout_and_unchanged_prefix(self):
        rng = np.random.default_rng(5101)
        x, w = rng.uniform(-2., 2., (2, 320 + WAIT + HORIZON, 2))
        y = np.r_[w[:256].prod(axis=1), x[256:].prod(axis=1)]
        rt = SelfGrowingRuntime(("u", "v"))
        _prefix(rt, x[:320], y[:320])
        counts = dict(rt.processor.dispatch_counts)
        work = rt.kernel.total_cost_spent
        pair = compare(rt, x[320:], y[320:], shuffle_seed=7)
        self.assertEqual(pair.index, 320)
        self.assertFalse(pair.initial)
        self.assertEqual(pair.distances, 576)
        self.assertEqual(rt.kernel.fact_clock, 320)
        self.assertEqual(dict(rt.processor.dispatch_counts), counts)
        self.assertEqual(rt.kernel.total_cost_spent, work)
        self.assertEqual(pair.skip.future.errors[:5], pair.study.future.errors[:5])
        self.assertGreater(sum(pair.skip.future.errors), sum(pair.study.future.errors))
        self.assertGreater(pair.study.first_trials, 0)
        self.assertGreater(pair.study.future.cost, pair.skip.future.cost)
        # Run the unchanged runtime on the same stream. Skipping only the
        # intervention must reproduce the host's actual subsequent choices.
        errors = []
        for j in range(320, 321 + HORIZON):
            out = rt.settle(rt.predict(x[j]), float(y[j]))
            if j > 320:
                errors.append(out["formal_err"])
        self.assertEqual(pair.skip.future.errors, tuple(errors))
        self.assertEqual(pair.skip.studies, 0)

    def test_changing_unseen_suffix_does_not_change_any_reading(self):
        streams = dict(cases(5101, ("product", "transient")))
        a, b = streams["product"], streams["transient"]
        self.assertNotEqual(a.study.future, b.study.future)
        self.assertEqual(replace(a, skip=b.skip, study=b.study, recall_us=b.recall_us), b)


if __name__ == "__main__":
    unittest.main()
