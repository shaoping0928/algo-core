import pickle
import unittest
from unittest.mock import patch

from core.arch import (
    PointerPath, PointerSearchConfig, ReferenceRuleController, RuleObservation,
)


def controller(**kwargs):
    return ReferenceRuleController(path_search=PointerSearchConfig(**kwargs))


def load(model, *rows):
    model.begin_episode()
    leaves = [model.remember_leaf(row) for row in rows]
    model.focus(model.group(leaves))
    return leaves


def teach(model, context, actual, baseline=None):
    result = model.forecast(context, baseline=baseline, learn=True)
    observation = model.observe_result(
        context, actual, prediction=result.value, rule=result.path,
    )
    assert observation.mode == "path"
    return observation.proposed


class PointerSearchTests(unittest.TestCase):
    def test_induction_is_not_validation_and_transfers_to_fresh_nodes(self):
        model = controller()
        rule = PointerPath(-2, (2, -1))
        for i in range(3):
            a, b, c, filler = range(4*i, 4*i+4)
            load(model, (c, b), (a, filler, b))
            self.assertIsNone(model.predict([a, -1]))
            self.assertEqual(teach(model, [a, -1], c), (rule,) if not i else ())
            self.assertEqual(model.rules.evidence[rule].hits, i)
        left, right = load(model, ("x", "?", "y"), ("z", "y"))
        saved = pickle.dumps(model.rules)
        result = model.forecast(["x", "."])
        self.assertEqual(result.value, "z")
        self.assertEqual(result.path, rule)
        self.assertEqual([e.record for e in result.trace], [left, right])
        self.assertEqual(model.select(["x", "."]), ("z", rule))
        self.assertEqual(pickle.dumps(model.rules), saved)
        model.focus(left)
        self.assertIsNone(model.predict(["x", "."]))

    def test_meeting_across_sibling_groups_and_signed_steps(self):
        model = controller(min_confirmations=1)
        for i in range(3):
            model.begin_episode()
            a, b, c, d, e = range(i*5, i*5+5)
            nodes = [model.remember_leaf(x) for x in [(a,b), (c,b), (c,d), (e,d)]]
            model.focus(model.group([model.group(nodes[::2]), model.group(nodes[1::2])]))
            if i < 2:
                teach(model, [a], e)
            else:
                self.assertEqual(model.select([a]), (e, PointerPath(-1, (1,-1,1,-1))))
                self.assertIsNone(model.predict([c]))

    def test_branch_guard_is_relative_and_absent_or_conflicting_guards_abstain(self):
        model = controller(min_confirmations=1)
        for i in range(3):
            a,b,c,d,k,l = range(i*6, i*6+6)
            load(model, (a,k,b), (a,l,d), (b,c), (99,k,98))
            if i < 2:
                teach(model, [a,k], c)
            else:
                result = model.forecast([a,k])
                self.assertEqual(result.value, c)
                self.assertTrue(result.path.guards)
                self.assertIsNone(model.predict([a,100]))
                load(model, (a,k,b), (a,k,d), (b,c), (d,99))
                self.assertIsNone(model.predict([a,k]))

    def test_no_future_index_or_double_settlement(self):
        model = controller()
        load(model, (1,2))
        model.forecast([1], learn=True)
        # A later observation would complete the path if it leaked in.
        model.focus(model.group([model.tree.focus_id, model.remember_leaf((2,3))]))
        self.assertIsNone(model.predict([1]))
        with self.assertRaises(RuntimeError):
            model.forecast([2], learn=True)
        with self.assertRaises(ValueError):
            model.observe_result([2], 3)
        self.assertEqual(model.observe_result([1], 3).proposed, ())
        with self.assertRaises(RuntimeError):
            model.observe_result([1], 3)
        model.forecast([1], learn=True)
        model.begin_episode()
        with self.assertRaises(RuntimeError):
            model.observe_failure([1], 3)

    def test_no_positive_gain_no_adoption_and_counterexample_demotes(self):
        model = controller(min_confirmations=1)
        load(model, (1,2), (2,3))
        self.assertEqual(teach(model, [1], 3, baseline=3), ())
        rule, = teach(model, [1], 3)
        load(model, (7,8), (8,9))
        teach(model, [7], 9, baseline=9)
        self.assertFalse(model.rules.verified(rule))
        load(model, (10,11), (11,12))
        teach(model, [10], 12, baseline=1)
        self.assertTrue(model.rules.verified(rule))
        teach(model, [10], 13, baseline=13)
        self.assertFalse(model.rules.verified(rule))
        self.assertEqual(model.rules.evidence[rule].misses, 1)

    def test_multiple_candidates_validate_independently_and_conflicts_fall_back(self):
        model = controller(min_confirmations=1)
        load(model, (1,3), (2,3))
        self.assertEqual(len(teach(model, [1,2], 3)), 2)
        load(model, (4,6), (5,6))
        teach(model, [4,5], 6)
        load(model, (7,9), (8,10))
        result = model.forecast([7,8], baseline=11)
        self.assertEqual((result.value, result.reason), (11, "conflict"))
        teach(model, [7,8], 9)
        self.assertEqual(model.select([7,8]), (9, PointerPath(-2, (1,))))

    def test_search_limits_and_cycle_rejection(self):
        for limit in (dict(max_hops=1), dict(max_expansions=1)):
            model = controller(**limit)
            load(model, (1,2), (2,3))
            self.assertEqual(teach(model, [1], 3), ())
        model = controller()
        load(model, (1,2), (2,3), (3,1))
        self.assertEqual(teach(model, [1], 1), ())
        for limit in (dict(max_tokens=3), dict(max_nodes=2)):
            model = controller(**limit)
            load(model, (1,2), (1,3))
            self.assertEqual(model.forecast([1], learn=True).reason, "budget")
            self.assertEqual(model.observe_result([1], 2).proposed, ())

    def test_extra_context_selects_the_applicable_depth_without_a_branch(self):
        from probes.pointer_search_probe import mixed
        control = mixed(7, 8, specialize=False)
        result = mixed(7, 8)
        self.assertFalse(control["verified"])
        self.assertEqual({len(p["offsets"]) for p in result["verified"]}, {2, 3, 4})
        for counts in result["totals"].values():
            self.assertEqual(counts["hits"], 8)

    def test_dead_branches_may_be_eliminated_but_not_pruned_to_force_uniqueness(self):
        model = controller(min_confirmations=1, resolve_width=2)
        for a in (10, 20):
            load(model, (a, a+1), (a+1, a+2), (a, a+3))
            teach(model, [a], a+2)
        load(model, (1, 4), (1, 2), (2, 3))
        self.assertEqual(model.predict([1]), 3)
        # Two complete paths conflict.
        load(model, (1, 4), (1, 2), (2, 3), (4, 5))
        self.assertIsNone(model.predict([1]))
        # A third branch exceeds the limit, regardless of record order.
        load(model, (1, 2), (2, 3), (1, 6), (1, 4))
        self.assertIsNone(model.predict([1]))

    def test_bounds_and_validation(self):
        with self.assertRaises(ValueError):
            controller(max_hops=0)
        with self.assertRaises(ValueError):
            PointerPath(-1, (0,))
        with self.assertRaises(ValueError):
            PointerPath(-1, (1,), ((0,-2,1),))
        model = ReferenceRuleController(max_rules=1, path_search=PointerSearchConfig())
        load(model, (1,3), (2,3))
        self.assertEqual(len(teach(model, [1,2], 3)), 1)
        self.assertEqual(len(model.rules.evidence), 1)

    def test_observation_contract_reports_settlement_and_proposals(self):
        model = controller(min_confirmations=1)
        load(model, (1, 2))
        result = model.forecast([1], baseline=0, learn=True)
        observation = model.observe_result(
            [1], 2, prediction=result.value, rule=result.path,
        )
        self.assertIsInstance(observation, RuleObservation)
        self.assertEqual(observation.mode, "path")
        self.assertEqual(observation.proposed, (PointerPath(-1, (1,)),))
        self.assertEqual(observation.settled, 0)
        self.assertTrue(observation.updated)
        self.assertEqual(observation.reason, "proposed")

    def test_context_window_is_explicit_and_rules_cannot_outgrow_it(self):
        with self.assertRaises(ValueError):
            PointerSearchConfig(window=0)
        with self.assertRaises(ValueError):
            controller(window=0)
        with self.assertRaises(ValueError):
            ReferenceRuleController(
                path_search=PointerSearchConfig(window=3), window=5,
            )
        model = controller(min_confirmations=1)
        self.assertIsNone(model.rules.window)
        load(model, (1, 2))
        context = (1, 901, 902, 903, 904, 905, 906, 907, 908, 909)
        model.forecast(context, learn=True)
        observation = model.observe_result(context, 2, prediction=None)
        self.assertEqual(observation.proposed, (PointerPath(-10, (1,)),))
        load(model, (1, "v"))
        context2 = (1, 801, 802, 803, 804, 805, 806, 807, 808, 809)
        model.forecast(context2, learn=True)
        model.observe_result(context2, "v")
        self.assertEqual(model.predict(context2), "v")
        model.rules.window = 2
        with self.assertRaises(ValueError):
            model.predict(context2)

    def test_settle_rolls_back_on_proposal_failure_and_can_retry(self):
        model = controller(min_confirmations=1)
        load(model, (1, 2), (2, 3))
        model.forecast([1], learn=True)
        pending = model.rules.pending
        evidence = pickle.dumps(model.rules.evidence)
        concepts = pickle.dumps(model.rules.concepts.snapshot([]))
        credit = pickle.dumps(model.rules.relay_policy.credit)
        with patch("core.arch.pointer_search._propose",
                   side_effect=RuntimeError("injected proposal failure")):
            with self.assertRaises(RuntimeError):
                model.observe_result([1], 3)
        self.assertIs(model.rules.pending, pending)
        self.assertEqual(pickle.dumps(model.rules.evidence), evidence)
        self.assertEqual(pickle.dumps(model.rules.concepts.snapshot([])), concepts)
        self.assertEqual(pickle.dumps(model.rules.relay_policy.credit), credit)
        observation = model.observe_result([1], 3)
        self.assertIsNone(model.rules.pending)
        self.assertEqual(observation.mode, "path")
        self.assertEqual(observation.proposed, (PointerPath(-1, (1, 1)),))
