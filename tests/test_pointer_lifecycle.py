import json
import pickle
import unittest
from unittest.mock import patch

from core.arch import DiscoveryConfig, InternalControlConfig, PointerFormula, PointerPath
from core.arch.internal_ledger import InternalLedger
from core.arch.pointer_search import PointerPrediction
from probes.pointer_birth_comparison import arm_configs, fit_with_births
from probes.pointer_lifecycle import PointerLifecycle, PointerVoteAudit
from probes.pointer_operand_reuse import CHILD, FIRST, SECOND, _samples
from probes.pointer_reuse_probe import run, stream
from tests.test_pointer_search import controller, load, teach
from tests.test_rule_discovery import limited


class PointerLifecycleTests(unittest.TestCase):
    def test_history_loss_is_a_counterfactual_and_followup_does_not_grant_credit(self):
        ctrl = limited(history=1)
        audit = PointerLifecycle()
        load(ctrl, ("a", "wrong"), ("b", "old"))
        audit.learn(ctrl, ("a", "b"), "old", "old")
        load(ctrl, ("c", "new"), ("d", "new"))
        _, view, _ = audit.learn(ctrl, ("c", "d"), "wrong", "new")
        child = PointerPath(-2, (1,))
        self.assertEqual(view.screen_displaced, (child,))
        self.assertIn(child, view.proposals)
        self.assertNotIn(child, ctrl.rules.evidence)
        self.assertEqual(audit.report()["rejected"]["attempts"], 0)
        load(ctrl, ("e", "right"), ("f", "wrong"))
        audit.learn(ctrl, ("e", "f"), "wrong", "right")
        report = audit.report()
        self.assertEqual(report["events"]["pruned_on_arrival"], 1)
        self.assertEqual(report["events"]["evicted"], 1)
        self.assertEqual(report["displaced_by_history"]["corrections"], 1)
        self.assertEqual(ctrl.rules.evidence[child].hits, 0)
        json.dumps(report, allow_nan=False)

    def test_auditing_does_not_change_bounded_training_or_ballots(self):
        docs = ["aX\naX", "a?X\naX", "aX\naY", "Wb\nbW"] * 6
        cfg = arm_configs()["discovery"]
        ctrl, stats = fit_with_births(cfg, docs, lambda _: "Y", max_rules=1, audit=True)
        base, expected = fit_with_births(cfg, docs, lambda _: "Y", max_rules=1)
        self.assertIn("rejected", stats.pop("lifecycle"))
        self.assertEqual(stats, expected)
        self.assertEqual(pickle.dumps(ctrl.rules), pickle.dumps(base.rules))

    def test_indirect_gain_accounts_for_substitutes_conflicts_and_harms(self):
        rules = controller().rules
        child = PointerPath(-2, (1,))
        parent = PointerPath(-3, (1,), formula=PointerFormula("mul", child))
        grandparent = PointerPath(-4, (1,), formula=PointerFormula("sub", parent))
        votes = [PointerPrediction(7, p) for p in (parent, grandparent)]
        audit = PointerVoteAudit()
        # Both voters use the child. Removing either voter alone changes nothing.
        audit.observe(rules, votes, 1, 7, 7,
                      operand_sources={parent: "retained", grandparent: "retained"})
        self.assertTrue(all(row["changes"] == 0 for row in audit.report()["direct"]))
        self.assertEqual(audit.report()["by_operand_source"]["retained"]["net_gain"], 1)
        self.assertEqual(audit.effects["indirect"][child]["net_gain"], 1)
        self.assertEqual(audit.effects["indirect"][parent]["changes"], 0)
        # The child also votes. With its consumers gone the conflict disappears.
        votes.append(PointerPrediction(3, child))
        audit.observe(rules, votes, 1, 1, 3)
        self.assertEqual(audit.effects["indirect"][child]["harms"], 1)
        self.assertEqual(audit.effects["indirect"][child]["net_gain"], 0)

    def test_transfer_across_gap_and_frozen_ablation(self):
        base, _, _ = run(2201, 1, 0)
        scores, state, detail = run(2201, 1, 1)
        self.assertEqual((base["fallback"], scores["correct"]), (24, 24))
        self.assertEqual((scores["operand_checks"], scores["operand_resolved"]), (1, 1))
        self.assertEqual(state, run(2201, 1, 1, audit=False)[1])
        self.assertEqual(detail["train"]["events"]["from_retained_definition"], 1)
        self.assertNotIn("from_embedded_operand", detail["train"]["events"])
        self.assertEqual(detail["train"]["parents_ever_verified"], 1)
        self.assertEqual(detail["held_out"]["indirect"][0]["net_gain"], 24)
        self.assertEqual(detail["held_out"]["by_operand_source"]["retained"]["net_gain"], 24)
        direct = run(2201, 0, 0)[2]
        self.assertEqual(direct["train"]["events"]["from_nonvoting_knowledge"], 1)
        self.assertEqual(direct["held_out"]["by_operand_source"]["independent"]["net_gain"], 24)
        self.assertEqual(run(2201, 0, 4, demo=False)[0]["correct"], 0)

    def test_embedded_operand_takes_precedence_over_retained_copy(self):
        child, first, second, _, _ = _samples(7, 1)
        for horizon in (0, 32):
            with self.subTest(horizon=horizon):
                options = DiscoveryConfig(operators=("add", "mul", "sub"), operand_horizon=horizon,
                                          control=InternalControlConfig())
                ctrl = controller(max_hops=1, evaluation="incremental", discovery=options)
                for rows, ctx, target in child + first:
                    load(ctrl, *rows)
                    teach(ctrl, ctx, target, -1)
                rules = ctrl.rules
                self.assertEqual(CHILD in dict(rules.discovery_state.operands), bool(horizon))
                checks = rules.discovery_stats.get("operand_checks", 0)
                audit = PointerLifecycle()
                rows, ctx, target = second[0]
                load(ctrl, *rows)
                _, view, _ = audit.learn(ctrl, ctx, -1, target)
                self.assertIn(SECOND, view.proposals)
                self.assertEqual(view.operand_parents[CHILD], FIRST)
                self.assertEqual(rules.discovery_stats.get("operand_checks", 0), checks)
                events = audit.report()["events"]
                self.assertEqual(events["from_embedded_operand"], 1)
                self.assertNotIn("from_retained_definition", events)
                for rows, ctx, target in second[1:4]:
                    load(ctrl, *rows)
                    audit.learn(ctrl, ctx, -1, target)
                effects = audit.report()["ballot_effects"]["by_operand_source"]
                self.assertEqual(effects["embedded"]["net_gain"], 1)
                self.assertNotIn("retained", effects)

    def test_skipped_read_has_empty_training_and_frozen_ballots(self):
        ctrl = controller(discovery=DiscoveryConfig(control=InternalControlConfig(budget=0)))
        load(ctrl, ("key", 2))
        audit = PointerLifecycle()
        answer, view, trials = audit.learn(ctrl, ("key",), 0, 2)
        self.assertTrue(view.skipped)
        self.assertEqual((answer.value, trials, view.proposals, view.screen_displaced),
                         (0, {}, (), ()))
        self.assertEqual(audit.votes.positions, 1)
        self.assertFalse(ctrl.rules.discovery_state.history)
        trace = {"votes": ("stale",)}
        ctrl.forecast(("key",), baseline=0, trace=trace)
        self.assertEqual(trace["votes"], ())

    def test_retained_version_gets_credit_after_expiry_and_settlement_retry(self):
        options = DiscoveryConfig(operators=("add", "sub", "mul"), operand_horizon=1,
                                  control=InternalControlConfig(log_capacity=2))
        ctrl = controller(max_hops=1, evaluation="incremental", discovery=options)
        rules = ctrl.rules
        for step, (rows, ctx, base, y) in enumerate(stream(2201, 1, 1, True), 1):
            load(ctrl, *rows)
            ctrl.forecast(ctx, baseline=base, learn=True)
            if step == 5:
                before = pickle.dumps((rules.discovery_state, rules.internal_control))
                with patch.object(InternalLedger, "append", side_effect=RuntimeError):
                    with self.assertRaises(RuntimeError):
                        ctrl.observe_result(ctx, y)
                self.assertEqual(before, pickle.dumps((rules.discovery_state, rules.internal_control)))
            ctrl.observe_result(ctx, y)
            policy = rules.internal_control
            if step == 3:
                verified = policy.operand_lineage(CHILD, None)
            if step == 4:
                self.assertFalse(rules.verified(CHILD))
                self.assertEqual(policy.retained_lineage, {CHILD: verified})
            if step == 5:
                self.assertEqual(policy.lineage[FIRST], verified)
                self.assertFalse(policy.retained_lineage)
                self.assertEqual(rules.discovery_stats["operand_checks"], 1)
        # The validating step before demotion supports the parent. Later
        # validations of the same path belong to a different use.
        self.assertEqual({c.step for c in policy.credits}, {1, 3, 5, 7})
        self.assertAlmostEqual(sum(c.gain for c in policy.last + policy.credits), 1.)

    def test_stopping_before_derive_does_not_read_or_renew_retained_paths(self):
        for budget in (0, 1):
            with self.subTest(budget=budget):
                options = DiscoveryConfig(operators=("add", "mul"), operand_horizon=1,
                                          control=InternalControlConfig(budget=budget))
                ctrl = controller(max_hops=1, discovery=options)
                ctrl.rules.discovery_state.operands = ((CHILD, 1),)
                load(ctrl, ("a", 3), ("b", 10))
                self.assertFalse(teach(ctrl, ("a", "b", 2), 36, -1))
                self.assertFalse(ctrl.rules.discovery_state.operands)
                self.assertEqual(ctrl.rules.discovery_stats["operand_expired"], 1)
                self.assertNotIn("operand_checks", ctrl.rules.discovery_stats)
                self.assertEqual(ctrl.rules.internal_control.last[-1].reason, "budget")

    def test_expiry_and_capacity_are_separate_limits(self):
        self.assertEqual(run(2201, 2, 1)[0]["correct"], 0)
        self.assertEqual(run(2201, 2, 4)[0]["correct"], 24)
        recent = run(2201, 4, 4, policy="recent")[0]
        self.assertEqual((recent["correct"], recent["operand_over_capacity"]), (0, 1))
        self.assertEqual(run(2201, 4, 4, capacity=2, policy="recent")[0]["correct"], 24)
        inactive = run(2201, 4, 4)[0]
        self.assertEqual((inactive["correct"], inactive["operand_over_capacity"]), (24, 0))
        self.assertEqual(run(2201, 5, 4)[0]["correct"], 0)
        self.assertEqual(run(2201, 5, 4, capacity=2)[0]["correct"], 0)

    def test_failed_settlement_and_cancel_leave_syntax_untouched(self):
        options = DiscoveryConfig(operators=("add", "sub", "mul"), operand_horizon=1, history=0)
        ctrl = controller(max_hops=1, evaluation="incremental", discovery=options)
        examples = iter(stream(2201, 1, 1, True))
        for _ in range(4):
            rows, ctx, base, y = next(examples)
            load(ctrl, *rows)
            teach(ctrl, ctx, y, base)
        rules = ctrl.rules
        child = PointerPath(-2, (1,), formula=PointerFormula("add", -1))
        self.assertEqual(rules.discovery_state.operands, ((child, 1),))
        self.assertFalse(rules.verified(child))
        # It is still usable when evicted, but carries no answer into the new view.
        del rules.evidence[child]
        rows, ctx, base, y = next(examples)
        before = pickle.dumps(rules.discovery_state)
        load(ctrl, *rows)
        ctrl.forecast(ctx, baseline=base, learn=True)
        load(ctrl, *rows)
        self.assertEqual(before, pickle.dumps(rules.discovery_state))
        trace = {}
        result = ctrl.forecast(ctx, baseline=base, learn=True, trace=trace)
        self.assertFalse(trace["votes"])
        self.assertEqual(result.value, base)
        self.assertNotIn(child, rules.pending[3])
        with patch("core.arch.rule_discovery.DiscoveryState.remember", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                ctrl.observe_result(ctx, y)
        self.assertEqual(before, pickle.dumps(rules.discovery_state))
        parent, = ctrl.observe_result(ctx, y).proposed
        self.assertEqual(parent.formula.operand, child)
        self.assertEqual(rules.evidence[parent].hits, 0)
        self.assertFalse(rules.discovery_state.operands)
        self.assertEqual(rules.discovery_stats["operand_checks"], 1)

    def test_invalid_operand_settings(self):
        for args in (dict(operand_horizon=-1), dict(operand_horizon=True),
                     dict(operand_capacity=0), dict(operand_capacity=1.5), dict(operand_policy="all")):
            with self.assertRaises(ValueError):
                DiscoveryConfig(operators=("sub",), **args)
        with self.assertRaises(ValueError):
            DiscoveryConfig(operand_horizon=1)
