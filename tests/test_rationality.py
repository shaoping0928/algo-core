import unittest

import numpy as np

from core.arch import (
    CandidateScore,
    ContextProfile,
    ExperienceScore,
    ExperienceTable,
    PointerCandidate,
    RationalityScorer,
    StructuredScore,
    aggregate_profiles,
    descriptor_similarity,
    mapping_similarity,
    profile_affinity,
    tags_similarity,
)


class ContextProfileTests(unittest.TestCase):
    def test_generic_descriptor_similarity(self):
        self.assertEqual(descriptor_similarity([1., 0.], [2., 0.]), 1.0)
        self.assertEqual(descriptor_similarity([1., 0.], [0., 1.]), 0.0)
        self.assertEqual(descriptor_similarity([0., 0.], [0., 0.]), 1.0)
        self.assertEqual(descriptor_similarity([1., 0.], [1., 0., 0.]), 0.0)
        self.assertEqual(
            descriptor_similarity(frozenset({"a", "b"}),
                                  frozenset({"b", "c"})),
            1.0 / 3.0,
        )
        self.assertEqual(descriptor_similarity("x", "x"), 1.0)
        self.assertEqual(descriptor_similarity("x", "y"), 0.0)
        self.assertAlmostEqual(
            mapping_similarity({"a": [1., 0.], "b": "x"},
                               {"a": [1., 0.], "c": "y"}),
            1.0 / 3.0,
        )
        self.assertEqual(
            mapping_similarity({"a": 1.}, {"a": 1., "b": 2.}),
            0.5,
        )
        self.assertAlmostEqual(tags_similarity(("a", "b"), ("b", "c")),
                               1.0 / 3.0)

    def test_profile_validation_and_aggregation(self):
        with self.assertRaises(ValueError):
            ContextProfile(channels={"": 1})
        with self.assertRaises(ValueError):
            ContextProfile(version=-1)
        with self.assertRaises(TypeError):
            ContextProfile(tags=([1],))
        first = ContextProfile(
            channels={"content": [1., 0.]},
            context={"ctx": [2., 0.]},
            tags=("a",), version=1,
        )
        second = ContextProfile(
            channels={"content": [0., 1.]},
            context={"ctx": [0., 2.]},
            tags=("b",), version=2,
        )
        summary = aggregate_profiles([first, second])
        self.assertEqual(summary.channels["content"], (0.5, 0.5))
        self.assertEqual(summary.context["ctx"], (1.0, 1.0))
        self.assertEqual(summary.tags, ("a", "b"))
        self.assertEqual(summary.version, 2)
        self.assertIsNone(aggregate_profiles([None]))
        partial = ContextProfile(
            channels={"content": [1., 0.]},
            context={"ctx": [0., 2.]},
        )
        self.assertAlmostEqual(profile_affinity(first, partial), 0.5)
        self.assertEqual(profile_affinity(None, first), 0.0)


class RationalityScorerTests(unittest.TestCase):
    def setUp(self):
        self.query = ContextProfile(
            channels={"c": [1., 0.]},
            context={"ctx": [1., 0.]},
            tags=("cue",),
        )
        self.candidate = PointerCandidate(
            content="answer",
            profile=ContextProfile(
                channels={"c": [1., 0.]},
                context={"ctx": [1., 0.]},
                tags=("cue",),
            ),
            node_id=7,
            region_score=1.0,
        )
        self.weak = PointerCandidate(
            content="other",
            profile=ContextProfile(
                channels={"c": [0., 1.]},
                context={"ctx": [0., 1.]},
                tags=("other",),
            ),
            node_id=8,
            region_score=0.2,
        )

    def test_structured_score_uses_only_applicable_components(self):
        scorer = RationalityScorer(use_experience=False)
        strong = scorer.score(self.query, self.candidate)
        weak = scorer.score(self.query, self.weak)
        self.assertEqual(strong.structured.total, 1.0)
        self.assertLess(weak.structured.total, strong.structured.total)
        self.assertEqual(strong.total, 1.0)
        context_only = PointerCandidate(
            content="x",
            profile=ContextProfile(context={"ctx": [1., 0.]}),
            region_score=1.0,
        )
        score = scorer.score(self.query, context_only)
        self.assertEqual(score.structured.total, 1.0)
        exact = PointerCandidate(content="exact", exact=True)
        self.assertEqual(scorer.score(self.query, exact).structured.total, 1.0)
        self.assertEqual(
            scorer.score(self.query, exact).structured.exact_support, 1.0,
        )

    def test_adoption_requires_probability_and_nonnegative_gain(self):
        score = CandidateScore(
            StructuredScore(total=0.9),
            ExperienceScore(positive_rate=0.7, mean_gain=0.2, support=2),
            0.7,
        )
        self.assertTrue(score.adoptable(0.5))
        self.assertFalse(score.adoptable(0.8))
        bad = CandidateScore(
            StructuredScore(total=0.9),
            ExperienceScore(positive_rate=0.7, mean_gain=-0.1, support=2),
            0.7,
        )
        self.assertFalse(bad.adoptable(0.5))

    def test_experience_table_backoff_smoothing_and_capacity(self):
        table = ExperienceTable(capacity=2, node_capacity=2, prior_strength=1.0)
        key = ("a", "b", "c")
        table.update(key, 1.0, node_id=7)
        result = table.query(key, node_id=7, prior=0.0)
        self.assertEqual(result.support, 1)
        self.assertEqual(result.node_support, 1)
        self.assertEqual(table.step, 1)
        self.assertGreater(result.positive_rate, 0.0)
        self.assertLess(result.positive_rate, 1.0)
        self.assertGreater(result.mean_gain, 0.0)
        # Longer query backs off to the shared prefix.
        backed = table.query(("a", "b", "c", "d"), prior=0.0)
        self.assertEqual(backed.support, 1)
        self.assertGreater(backed.positive_rate, 0.0)
        table.update(("a", "b", "x"), -1.0)
        table.update(("a", "b", "y"), 1.0)
        self.assertLessEqual(len(table.entries), 2)
        self.assertLessEqual(len(table.nodes), 2)
        with self.assertRaises(ValueError):
            table.query(key, min_prefix=4)
        isolated = table.query(("z", "b", "c"), prior=0.5, min_prefix=1)
        self.assertEqual(isolated.support, 0)
        self.assertEqual(isolated.positive_rate, 0.5)

    def test_scorer_observation_changes_future_scores(self):
        scorer = RationalityScorer(use_experience=True, prior_strength=1.0)
        before = scorer.score(self.query, self.weak)
        self.assertEqual(before.experience.support, 0)
        self.assertEqual(before.total, before.structured.total)
        signature = scorer.observe(
            self.weak, before.structured, gain=1.0,
        )
        self.assertIsNotNone(signature)
        after = scorer.score(self.query, self.weak)
        self.assertEqual(after.experience.support, 1)
        self.assertEqual(after.experience.node_support, 1)
        self.assertGreater(after.experience.mean_gain, 0.0)
        self.assertGreater(after.total, before.total)

    def test_disabled_experience_does_not_update_table(self):
        scorer = RationalityScorer(use_experience=False)
        score = scorer.score(self.query, self.candidate)
        self.assertIsNone(scorer.observe(self.candidate, score.structured, 1.0))
        self.assertEqual(scorer.table.step, 0)
        self.assertEqual(scorer.table.entries, {})


class ValidationTests(unittest.TestCase):
    def test_invalid_constructor_values(self):
        with self.assertRaises(ValueError):
            RationalityScorer(bins=0)
        with self.assertRaises(ValueError):
            RationalityScorer(use_experience=1)
        with self.assertRaises(ValueError):
            RationalityScorer(use_node_experience=1)
        with self.assertRaises(ValueError):
            ExperienceTable(capacity=0)
        with self.assertRaises(ValueError):
            ExperienceTable(prior_strength=0)
        with self.assertRaises(ValueError):
            PointerCandidate(content=1, source_kind="")
        with self.assertRaises(ValueError):
            PointerCandidate(content=1, exact=1)
        with self.assertRaises(ValueError):
            PointerCandidate(content=1, region_score=float("nan"))


if __name__ == "__main__":
    unittest.main()
