import json
import pickle
import unittest

from core.arch import (
    DiscoveryConfig, InternalControlConfig, PointerFormula, PointerPath, PointerSearchConfig,
    ReferenceRuleController,
)
from core.arch.feature_relay import ConceptLink
from probes.pointer_rejection_audit import PointerRejectionAudit
from tests.test_derived_pointer import snapshot
from tests.test_pointer_search import controller, load


class PointerRejectionAuditTests(unittest.TestCase):
    def test_only_later_facts_count_and_reserve_reentry_stops_followup(self):
        model = ReferenceRuleController(
            path_search=PointerSearchConfig(max_hops=1, discovery=DiscoveryConfig()),
            max_rules=1,
        )
        audit = PointerRejectionAudit()
        ctx = ("a", "b")
        load(model, ("a", "z"), ("b", "z"))
        first = model.forecast(ctx, baseline="miss", learn=True)
        audit.forecast(model.rules.pending[0], first.value)
        model.observe_result(ctx, "z")
        waiting, = model.rules.discovery_state.waiting
        audit.settle("z", [waiting], model.rules.evidence.keys())
        self.assertEqual(audit.report()["attempts"], 0)

        anchor = ctx[waiting.query_offset]
        load(model, (anchor, "new"))
        second = model.forecast(ctx, baseline="miss", learn=True)
        frozen = pickle.dumps(model.rules)
        audit.forecast(model.rules.pending[0], second.value)
        self.assertEqual(pickle.dumps(model.rules), frozen)
        model.focus(model.remember_leaf((anchor, "changed")))
        model.observe_result(ctx, "new")
        self.assertIn(waiting, model.rules.evidence)
        frozen = pickle.dumps(model.rules)
        audit.settle("new", [], model.rules.evidence.keys())
        self.assertEqual(pickle.dumps(model.rules), frozen)
        audit.forecast(snapshot(ctx, (anchor, "next")), None)
        audit.settle("next", [], model.rules.evidence.keys())
        report = audit.report()
        for key in ("readmitted", "attempts", "resolved", "hits", "corrections",
                    "reserve_overlap", "reserve_corrections"):
            self.assertEqual(report[key], 1, key)
        self.assertEqual(report["tracked"], 0)
        self.assertEqual(report["examples"]["corrections"]["trialled"], 2)
        self.assertEqual(report["closed_intervals"]["positive"], 1)
        self.assertEqual(report["examples"]["best_interval"]["reason"], "readmitted")

    def test_boolean_is_distinct_from_number_in_all_comparisons(self):
        audit = PointerRejectionAudit()
        view = snapshot(("key",), ("key", True))
        audit.forecast(view, None)
        audit.settle(True, [PointerPath(-1, (1,))], ())
        for issued, actual in [(1, True), (1, 1), (True, True), (True, False), (1, 2)]:
            audit.forecast(view, issued)
            audit.settle(actual, (), ())
        report = audit.report()
        self.assertEqual((report["agreements"], report["both_wrong"], report["hits"]), (2, 2, 2))
        self.assertEqual((report["corrections"], report["harms"], report["net_gain"]), (1, 1, 0))
        json.dumps(report, allow_nan=False)

    def test_bounded_rotation_includes_misses_and_does_not_refresh_age(self):
        view = snapshot(("a", "b"), ("a", 3), ("b", 7))
        unresolved = PointerPath(-1, (2,))
        valid = PointerPath(-2, (1,))
        audit = PointerRejectionAudit(capacity=2, probes=1, horizon=2)
        audit.forecast(view, 0)
        audit.settle(3, [unresolved, unresolved, valid, PointerPath(-1, (1,))], ())
        audit.forecast(view, 0)
        audit.settle(3, [unresolved], ())
        self.assertEqual(audit.report()["resolved"], 0)
        audit.forecast(view, 0)
        audit.settle(3, (), ())
        report = audit.report()
        self.assertEqual((report["queued"], report["skipped_capacity"]), (2, 1))
        self.assertEqual((report["attempts"], report["resolved"], report["net_gain"]), (2, 1, 1))
        self.assertEqual((report["expired"], report["tracked"]), (2, 0))
        self.assertEqual(report["closed_intervals"],
                         dict(unresolved=1, neutral=0, positive=1, negative=0))

    def test_skipped_read_ages_queue_without_spending_a_trial_or_rotating(self):
        audit = PointerRejectionAudit(probes=1, horizon=2)
        view = snapshot(("a", "b"), ("a", 3), ("b", 7))
        audit.forecast(view, 0)
        audit.settle(3, [PointerPath(-2, (1,)), PointerPath(-1, (1,))], ())
        model = controller(discovery=DiscoveryConfig(control=InternalControlConfig(budget=0)))
        load(model, ("a", 3), ("b", 7))
        model.forecast(("a", "b"), baseline=0, learn=True)
        audit.forecast(model.rules.pending[0], 0)
        audit.settle(3, (), ())
        audit.forecast(view, 0)
        audit.settle(3, (), ())
        report = audit.report()
        self.assertEqual((report["skipped_steps"], report["overflow_steps"]), (1, 0))
        self.assertEqual((report["attempts"], report["hits"], report["expired"]), (1, 1, 2))

    def test_skip_live_concepts_resolve_nested_path_and_never_use_partial_index(self):
        child = PointerPath(-2, (1,), formula=PointerFormula("add", -1))
        parent = PointerPath(-3, (1,), formula=PointerFormula("mul", child))
        linked = PointerPath(-1, (1, 1), link=ConceptLink(1, "root", 1))
        view = snapshot(("a", "b", 4), ("a", 11), ("b", 7))
        audit = PointerRejectionAudit()
        audit.forecast(view, 0)
        audit.settle(121, [linked, parent], ())
        model = controller(max_tokens=1)
        load(model, ("a", 11))
        model.forecast(("a",), learn=True)
        audit.forecast(model.rules.pending[0], 0)
        audit.settle(121, (), ())
        audit.forecast(view, 0)
        audit.settle(121, (), ())
        report = audit.report()
        self.assertEqual((report["overflow_steps"], report["skipped_link"]), (1, 1))
        self.assertEqual((report["attempts"], report["net_gain"]), (1, 1))
        json.dumps(report, allow_nan=False)

    def test_budget_and_pending_guards(self):
        for kwargs in (dict(capacity=False), dict(probes=0), dict(horizon=-1)):
            with self.assertRaises(ValueError):
                PointerRejectionAudit(**kwargs)
        audit = PointerRejectionAudit()
        view = snapshot(("key",), ("key", 2))
        with self.assertRaises(RuntimeError):
            audit.settle(2, (), ())
        audit.forecast(view, None)
        with self.assertRaises(RuntimeError):
            audit.forecast(view, None)
        with self.assertRaises(ValueError):
            audit.settle(None, (), ())
        audit.settle(2, (), ())
        self.assertEqual(audit.report()["steps"], 1)
