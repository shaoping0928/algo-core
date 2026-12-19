import unittest

from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory
from core.arch.stage_values import ArrivalValue, arrival_values


def step(name, reward, *, pain=0., terminal=True):
    return StageStep(((0, 0.),), (name,) if name else (),
                     "terminal" if terminal else "commit", dopamine=reward, pain=pain)


def fit(*episodes, gamma=0.):
    paths = tuple(Trajectory(steps) for steps in episodes)
    admitted = {tag: 1. for steps in episodes for item in steps for tag in item.signals}
    return arrival_values(build_passage_memory(paths, admitted, (0,)), paths, gamma)


class StageValueSplitTests(unittest.TestCase):
    def test_single_safe_destination_only_has_survival_evidence(self):
        edges, defaults = fit(
            (step(None, 999., terminal=False), step("x", 1., terminal=False), step(None, 4.)),
            (step(None, 0., pain=1.),),
            (step("y", 100., terminal=False),),
            gamma=.5,
        )
        x = edges["start", "x"]
        self.assertEqual(x, ArrivalValue(1, 3., 2.))
        self.assertEqual(hash(x), hash(ArrivalValue(1, 3., 2.)))
        self.assertNotIn(("start", "y"), edges)
        for estimate in (x, defaults["x"], defaults["pass"]):
            self.assertEqual((estimate.survival, estimate.within_safe), (2., 0.))
            self.assertEqual((estimate.safe_support, estimate.failed_support,
                              estimate.alternative_support), (1, 1, 0))
        self.assertEqual(edges["x", "terminal"].safe_support, 1)

    def test_sibling_contrast_can_be_negative_with_a_positive_survival_component(self):
        edges, defaults = fit(
            (step("x", 5.),), (step("y", 1.),), (step("y", 1.),),
            (step("x", 0., pain=1.),),
        )
        x, y = edges["start", "x"], edges["start", "y"]
        self.assertEqual((x.alternative_support, y.alternative_support), (2, 1))
        self.assertAlmostEqual(x.survival, 5. / 6.)
        self.assertEqual(y.survival, x.survival)
        self.assertAlmostEqual(x.within_safe, 8. / 3.)
        self.assertAlmostEqual(y.within_safe, -4. / 3.)
        self.assertLess(y.advantage, 0.)
        for item in (*edges.values(), *defaults.values()):
            self.assertAlmostEqual(item.advantage, item.survival + item.within_safe)

    def test_pooled_contrasts_use_target_frequency_and_unique_source_counts(self):
        enter = step("relay", 0., terminal=False)
        edges, defaults = fit(
            (step("x", 12.),), (step("x", 12.),),
            (enter, step("x", 1.)), (enter, step("y", 5.)), (enter, step(None, 0., pain=1.)),
        )
        x = defaults["x"]
        self.assertEqual((x.support, x.safe_support, x.failed_support, x.alternative_support),
                         (3, 7, 1, 4))
        self.assertAlmostEqual(x.within_safe, (2. * (12. - 24. / 5.) - 2.) / 3.)
        self.assertAlmostEqual(x.survival, 4. / 9.)
        self.assertAlmostEqual(x.advantage, x.survival + x.within_safe)
        self.assertLess(edges["relay", "x"].within_safe, 0.)
        pooled = defaults["pass"]
        self.assertEqual((pooled.support, pooled.safe_support, pooled.failed_support,
                          pooled.alternative_support), (7, 7, 1, 7))
        self.assertAlmostEqual(pooled.within_safe, 0.)

    def test_unrelated_sources_do_not_create_comparison_evidence(self):
        _, defaults = fit((step("x", 100., terminal=False), step("x", 1.)))
        self.assertEqual(defaults["x"].alternative_support, 0)
        self.assertEqual(defaults["x"].within_safe, 0.)
        edges, _ = fit((step("x", 1.),), (step("y", 1.),))
        self.assertEqual(edges["start", "x"].alternative_support, 1)
        self.assertEqual(edges["start", "x"].within_safe, 0.)

    def test_all_failed_or_unfinished_has_no_arrival_price(self):
        self.assertEqual(fit((step(None, 0., pain=1.),), (step("x", 4., terminal=False),)), ({}, {}))

    def test_pass_fallback_counts_a_same_named_cut_only_once(self):
        _, defaults = fit((step("pass", 3.),), (step("x", 1.),))
        pooled = defaults["pass"]
        self.assertEqual((pooled.support, pooled.safe_support, pooled.value), (2, 2, 2.))
        self.assertEqual(pooled.within_safe, 0.)


if __name__ == "__main__":
    unittest.main()
