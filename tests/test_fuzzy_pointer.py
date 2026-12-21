import hashlib
import unittest

import numpy as np

from core.arch import (
    ContextProfile,
    FuzzyPointerConfig,
    FuzzyReferenceController,
    PointerSearchConfig,
    RationalityScorer,
    ReferenceRuleController,
    default_loss,
)
from core.arch.fuzzy_pointer import PROFILE_METADATA_KEY


def embed(tokens, width=32):
    values = [0.0] * width
    for token in tokens:
        digest = hashlib.sha256(str(token).encode()).digest()
        values[int.from_bytes(digest[:4], "big") % width] += 1.0
    return tuple(values)


def build_scene(*, use_experience=True, **config):
    controller = FuzzyReferenceController(config=FuzzyPointerConfig(
        use_experience=use_experience, **config,
    ))
    entities = ("e0", "e1")
    leaves = {}
    groups = []
    for entity in entities:
        children = []
        for cue, value in (("c0", entity + "-main"), ("c1", entity + "-decoy")):
            node = controller.remember(
                value,
                ContextProfile(context={"ctx": embed((entity, cue))}),
            )
            leaves[entity, cue] = node
            children.append(node)
        groups.append(controller.group(children))
    root = controller.group(groups)
    controller.focus(root)
    return controller, root, groups, leaves


class FuzzyPointerTests(unittest.TestCase):
    def test_region_activation_and_candidate_rationality_select_answer(self):
        controller, root, groups, leaves = build_scene()
        query = ContextProfile(context={"ctx": embed(("e0", "c0"))})
        result = controller.forecast(
            ("e0", "c0"), query, baseline="fallback", learn=True,
        )
        self.assertEqual(result.value, "e0-main")
        self.assertEqual(result.reason, "selected")
        self.assertIsNotNone(result.candidate)
        self.assertEqual(result.candidate.node_id, leaves["e0", "c0"])
        self.assertFalse(result.candidate.exact)
        self.assertTrue(result.regions)
        self.assertEqual(len(result.scored), 4)
        self.assertTrue(result.score.adoptable())
        self.assertAlmostEqual(result.score.structured.context, 1.0)
        self.assertGreater(result.score.structured.structure, 0.0)
        self.assertEqual(
            controller.tree.graph.get(leaves["e0", "c0"]).metadata[
                PROFILE_METADATA_KEY
            ],
            query,
        )
        # Group summaries aggregate child profiles.
        summary = controller.tree.graph.get(groups[0]).metadata[
            PROFILE_METADATA_KEY
        ]
        self.assertIsInstance(summary, ContextProfile)
        self.assertEqual(len(summary.context["ctx"]), 32)

        before = controller.experience.step
        observation = controller.observe_result(
            "e0-main", context=("e0", "c0"), prediction=result.value,
        )
        self.assertEqual(observation.settled, len(result.scored))
        self.assertTrue(observation.updated)
        self.assertEqual(controller.experience.step, before + len(result.scored))
        self.assertTrue(controller.experience.entries)
        self.assertTrue(any(
            key[1] == leaves["e0", "c0"]
            for key in controller.experience.nodes
        ))
        # Frozen read does not update experience.
        step = controller.experience.step
        selected = controller.predict(("e0", "c0"), query)
        self.assertEqual(selected, "e0-main")
        self.assertEqual(controller.experience.step, step)

    def test_focus_bounds_range_and_unknown_profile_falls_back(self):
        controller, root, groups, leaves = build_scene()
        controller.focus(groups[1])
        query = ContextProfile(context={"ctx": embed(("e0", "c0"))})
        result = controller.forecast(("e0", "c0"), query, baseline="fallback")
        candidate_nodes = {
            item.candidate.node_id for item in result.scored
        }
        self.assertTrue(candidate_nodes <= {
            leaves["e1", "c0"], leaves["e1", "c1"],
        })
        fallback = controller.forecast(None, None, baseline="fallback")
        self.assertEqual(fallback.value, "fallback")
        self.assertEqual(fallback.reason, "low_confidence")
        self.assertIsNone(fallback.candidate)

    def test_budget_overflow_and_invalid_settlement(self):
        controller, root, groups, leaves = build_scene(max_candidates=1)
        query = ContextProfile(context={"ctx": embed(("e0", "c0"))})
        result = controller.forecast(
            ("e0", "c0"), query, baseline="fallback", learn=True,
        )
        self.assertEqual((result.value, result.reason), ("fallback", "budget"))
        self.assertEqual(result.scored, ())
        self.assertEqual(controller.observe_result("fallback").reason,
                         "no_candidates")
        model, _, _, _ = build_scene(max_nodes=1)
        result = model.forecast(
            ("e0", "c0"),
            ContextProfile(context={"ctx": embed(("e0", "c0"))}),
            baseline="fallback",
        )
        self.assertEqual((result.value, result.reason), ("fallback", "budget"))

        model, _, _, _ = build_scene()
        query = ContextProfile(context={"ctx": embed(("e0", "c0"))})
        result = model.forecast(("e0", "c0"), query, baseline="fallback",
                                learn=True)
        with self.assertRaises(ValueError):
            model.observe_result("e0-main", context=("wrong",))
        with self.assertRaises(ValueError):
            model.observe_result("e0-main", prediction="wrong")
        self.assertIsNotNone(model.pending)
        model.observe_result("e0-main")
        self.assertIsNone(model.pending)
        with self.assertRaises(RuntimeError):
            model.observe_result("e0-main")

    def test_experience_disabled_keeps_table_empty(self):
        controller, _, _, _ = build_scene(use_experience=False)
        query = ContextProfile(context={"ctx": embed(("e0", "c0"))})
        result = controller.forecast(("e0", "c0"), query, baseline="fallback",
                                     learn=True)
        self.assertEqual(result.value, "e0-main")
        controller.observe_result("e0-main")
        self.assertEqual(controller.experience.step, 0)
        self.assertEqual(controller.experience.entries, {})

    def test_exact_pointer_is_a_strong_candidate_and_conflict_abstains(self):
        exact = ReferenceRuleController(window=8)
        fuzzy = FuzzyReferenceController(
            exact=exact, config=FuzzyPointerConfig(use_experience=False),
        )
        fuzzy.begin_episode()
        leaf = exact.tree.remember_leaf((1, 2))
        exact.tree.focus(leaf)
        exact.observe_result((1,), 2, prediction=-1)
        result = fuzzy.forecast((1,), None, baseline="fallback")
        self.assertEqual(result.value, 2)
        self.assertEqual(result.reason, "selected")
        self.assertTrue(result.candidate.exact)
        self.assertEqual(result.candidate.source_kind, "exact")
        self.assertEqual(result.score.structured.exact_support, 1.0)

        # A perfectly matching soft candidate with a different value conflicts.
        conflict = ReferenceRuleController(window=8)
        model = FuzzyReferenceController(
            exact=conflict, config=FuzzyPointerConfig(use_experience=False),
        )
        model.begin_episode()
        exact_leaf = model.remember_leaf((1, 2))
        model.tree.focus(exact_leaf)
        conflict.observe_result((1,), 2, prediction=-1)
        profile = ContextProfile(context={"ctx": (1.0, 0.0)})
        soft = model.remember(3, profile)
        group = model.group((exact_leaf, soft), profile=profile)
        model.focus(group)
        result = model.forecast((1,), profile, baseline="fallback")
        self.assertEqual(result.value, "fallback")
        self.assertEqual(result.reason, "conflict")

    def test_exact_path_uses_the_same_baseline_without_learning_twice(self):
        for mode in ("incremental", "conditional"):
            for trained_against in (None, 0):
                with self.subTest(mode=mode, trained_against=trained_against):
                    exact = ReferenceRuleController(
                        path_search=PointerSearchConfig(evaluation=mode))
                    exact.focus(exact.remember_leaf((1, 2)))
                    for _ in range(3):
                        exact.forecast((1,), baseline=trained_against, learn=True)
                        exact.observe_result((1,), 2)
                    fuzzy = FuzzyReferenceController(
                        exact=exact, config=FuzzyPointerConfig(use_experience=False))
                    # Fuzzy settlement must leave the exact learner's own
                    # factual forecast untouched, even when the two coexist.
                    exact.forecast((1,), baseline=trained_against, learn=True)
                    pending = exact.rules.pending
                    for baseline in (None, 0, 2):
                        result = fuzzy.forecast((1,), baseline=baseline, learn=True)
                        values = [item.candidate.content for item in result.scored
                                  if item.candidate.exact]
                        admitted = (baseline is None) == (trained_against is None)
                        self.assertEqual(values, [2] if admitted else [])
                        self.assertEqual(result.value, 2 if admitted else baseline)
                        fuzzy.settle(2)
                        self.assertIs(exact.rules.pending, pending)
                    exact.observe_result((1,), 2)
                    self.assertEqual(next(iter(exact.rules.evidence.values())).hits, 3)

    def test_shared_tree_and_scorer_can_be_injected(self):
        base = FuzzyReferenceController()
        shared = FuzzyReferenceController(
            tree=base.tree, scorer=base.scorer,
            config=FuzzyPointerConfig(use_experience=False),
        )
        self.assertIs(shared.tree, base.tree)
        self.assertIs(shared.runtime, base.runtime)
        self.assertIs(shared.scorer, base.scorer)
        exact = ReferenceRuleController()
        with self.assertRaises(ValueError):
            FuzzyReferenceController(exact=exact, tree=base.tree)
        with self.assertRaises(TypeError):
            FuzzyReferenceController(tree=object())
        with self.assertRaises(TypeError):
            FuzzyReferenceController(scorer=object())

    def test_shared_scorer_separates_node_stats_by_tree_scope(self):
        first = FuzzyReferenceController()
        second = FuzzyReferenceController(scorer=first.scorer)
        self.assertNotEqual(first.node_scope, second.node_scope)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        leaf = first.remember("answer", query)
        first.focus(first.group((leaf,)))
        result = first.forecast(("q",), query, baseline="fallback",
                                learn=True)
        first.observe_result("answer", prediction=result.value)
        self.assertTrue(any(
            key[0] == first.node_scope for key in first.experience.nodes
        ))
        self.assertFalse(any(
            key[0] == second.node_scope for key in first.experience.nodes
        ))
        leaf2 = second.remember("answer-2", query)
        second.focus(second.group((leaf2,)))
        other = second.forecast(("q",), query, baseline="fallback")
        self.assertEqual(other.score.experience.node_support, 0)

    def test_validation_and_default_loss(self):
        for kwargs in (
            dict(max_regions=0), dict(max_nodes=0), dict(max_candidates=0),
            dict(use_exact=1), dict(use_experience=1),
            dict(use_node_experience=1), dict(score_bins=0),
            dict(prior_strength=0), dict(adoption_threshold=1.5),
        ):
            with self.assertRaises(ValueError):
                FuzzyPointerConfig(**kwargs)
        with self.assertRaises(TypeError):
            FuzzyReferenceController(config=object())
        with self.assertRaises(TypeError):
            FuzzyReferenceController(exact=object())
        with self.assertRaises(TypeError):
            FuzzyReferenceController(loss=3)
        with self.assertRaises(TypeError):
            FuzzyReferenceController().forecast(profile=object())
        self.assertEqual(default_loss(1, 1), 0.0)
        self.assertEqual(default_loss(1, 2), 1.0)
        self.assertEqual(
            default_loss(np.array([1., 2.]), np.array([1., 2.])), 0.0,
        )
        self.assertEqual(
            default_loss(np.array([1., 2.]), np.array([1., 3.])), 0.5,
        )


if __name__ == "__main__":
    unittest.main()
