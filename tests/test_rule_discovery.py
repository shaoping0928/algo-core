import pickle
import unittest
from unittest.mock import patch

from core.arch import (
    DiscoveryConfig, EdgeBank, PointerFormula, PointerPath,
    PointerSearchConfig, ReferenceRuleController,
)
from tests.test_pointer_search import controller, load, teach


def limited(**options):
    return ReferenceRuleController(
        path_search=PointerSearchConfig(max_hops=1, discovery=DiscoveryConfig(**options)),
        max_rules=1,
    )


class DiscoveryTests(unittest.TestCase):
    def test_recursive_derivation_uses_only_prior_verified_operands(self):
        child = PointerPath(-2, (1,), formula=PointerFormula("add", -1))
        parent = PointerPath(-3, (1,), formula=PointerFormula("mul", child))
        for depth in (1, 2):
            model = controller(max_hops=1, evaluation="incremental",
                               discovery=DiscoveryConfig(operators=("add", "mul"), depth=depth))
            for i in range(8):
                a, b = f"a{i}", f"b{i}"
                x, y, z = 5+i, 17+3*i, 2+i
                load(model, (a, x), (b, y))
                ctx = [a, b, z]
                target = (y+z) if i < 3 else x*(y+z)
                self.assertNotIn(target, (x, y, z))
                if i == 3:
                    self.assertEqual(model.forecast(ctx, baseline=-1).value, 31)
                    self.assertTrue(model.rules.verified(child))
                if i >= 6:
                    before = pickle.dumps(model.rules)
                    result = model.forecast(ctx, baseline=-1)
                    self.assertEqual(result.value, target if depth == 2 else -1)
                    self.assertEqual(before, pickle.dumps(model.rules))
                    continue
                new = teach(model, ctx, target, -1)
                if i == 0:
                    self.assertEqual(new, (child,))
                if i == 3:
                    self.assertEqual(new, (parent,) if depth == 2 else ())
                for path in new:
                    self.assertEqual(model.rules.evidence[path].hits, 0)
                    self.assertFalse(model.rules.verified(path))

    def test_numerical_operators_require_an_explicit_domain(self):
        for discovery in (None, DiscoveryConfig()):
            model = controller(discovery=discovery)
            load(model, (100, 5))
            self.assertFalse(teach(model, (3, 100), 8))
        with self.assertRaises(ValueError):
            PointerSearchConfig(discovery=True)
        with self.assertRaises(ValueError):
            DiscoveryConfig(operators=("unknown",))

    def test_logical_outputs_cannot_claim_numeric_credit(self):
        model = controller(discovery=DiscoveryConfig(operators=("xor",)), min_confirmations=1)
        load(model, ("a", False))
        path, = teach(model, ["a", True], True, baseline=1)
        self.assertEqual(path.formula, PointerFormula("xor", -1))
        load(model, ("b", True))
        teach(model, ["b", False], 1)
        stat = model.rules.evidence[path]
        self.assertEqual((stat.hits, stat.misses), (0, 1))
        self.assertFalse(model.rules.verified(path))

    def test_verified_prefix_can_extend_even_when_the_ordinary_beam_is_full(self):
        model = controller(discovery=DiscoveryConfig(), max_hops=2, min_confirmations=1,
                           balanced_frontier=True, beam=1)
        for i in range(2):
            load(model, ("a", "b"))
            teach(model, ["a", "unused"], "b")
        # A more recent anchor wins the one-slot ordinary frontier.
        load(model, ("a", "b"), ("b", "c"), ("other", "noise"))
        child = PointerPath(-2, (1, 1))
        self.assertEqual(teach(model, ["a", "other"], "c"), (child,))
        self.assertEqual(model.rules.discovery_stats["extended"], 1)
        self.assertEqual(model.rules.evidence[child].hits, 0)

    def test_associations_prioritize_only_frozen_anchors(self):
        model = controller(discovery=DiscoveryConfig(), max_hops=1, beam=1,
                           balanced_frontier=True)
        bank = EdgeBank()
        bank.observe_association(0, 2)
        model.rules.bind_discovery_associations(bank, {"a": 0, "b": 1, "detail": 2})
        load(model, ("a", "z", "detail"), ("b", "wrong"))
        model.forecast(["a", "b"], learn=True)
        bank.observe_association(1, 2, amount=100)
        outcome = model.observe_result(["a", "b"], "z")
        self.assertEqual(outcome.proposed, (PointerPath(-2, (1,)),))
        self.assertFalse(model.predict(["a", "b"]))

    def test_history_orders_untried_paths_without_giving_credit(self):
        model = limited(history=1)
        # Baseline was right. The first anchor would have contradicted it.
        load(model, ("a", "wrong"), ("b", "old"))
        teach(model, ["a", "b"], "old", "old")
        load(model, ("c", "new"), ("d", "new"))
        path, = teach(model, ["c", "d"], "new")
        self.assertEqual(path, PointerPath(-1, (1,)))
        self.assertEqual(model.rules.discovery_stats["screen_matches"], 2)
        self.assertEqual(model.rules.evidence[path].hits, 0)
        self.assertEqual(len(model.rules.discovery_state.history), 1)

    def test_reserve_is_nonvoting_and_settles_only_a_frozen_trial(self):
        model = limited(reserve=1, probes=1)
        load(model, ("a", "z"), ("b", "z"))
        teach(model, ["a", "b"], "z")
        waiting, = model.rules.discovery_state.waiting
        anchor = ["a", "b"][waiting.query_offset]
        # No spare trial when the resident already resolves.
        model.forecast(["a", "b"], learn=True)
        self.assertEqual(model.rules.pending[0].recalled, ())
        load(model, (anchor, "x"))  # cancel
        result = model.forecast(["a", "b"], baseline="wrong", learn=True)
        self.assertEqual(result.value, "wrong")
        self.assertEqual(model.rules.pending[3], {waiting: "x"})
        model.focus(model.remember_leaf((anchor, "mutated")))
        before = pickle.dumps(model.rules.discovery_state)
        with patch.object(model.rules, "_prune", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                model.observe_result(["a", "b"], "x")
        self.assertEqual(before, pickle.dumps(model.rules.discovery_state))
        model.observe_result(["a", "b"], "x")
        self.assertEqual(model.rules.discovery_stats["reserve_trials"], 1)
        self.assertEqual(model.rules.discovery_stats["reserve_hits"], 1)
        self.assertEqual(model.rules.evidence[waiting].hits, 1)
        self.assertFalse(model.rules.verified(waiting))
        self.assertNotIn(waiting, model.rules.discovery_state.waiting)

    def test_overflow_does_not_store_a_partial_history(self):
        model = controller(discovery=DiscoveryConfig(), max_tokens=1)
        load(model, ("a", "b"))
        self.assertFalse(teach(model, ["a"], "b"))
        self.assertFalse(model.rules.discovery_state.history)
