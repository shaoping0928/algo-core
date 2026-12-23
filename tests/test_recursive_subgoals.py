import pickle
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from core.arch import DiscoveryConfig, InternalControlConfig, PointerFormula, PointerPath
from core.arch.derived_pointer import derive, formula_depth
from core.arch.internal_ledger import InternalLedger
from core.arch.pointer_search import PointerPrediction
from core.arch.rule_demand import DiscoveryDemand
from probes.pointer_intermediate_trace import OPS, run
from probes.pointer_lifecycle import PointerLifecycle
from probes.pointer_operand_reuse import CHILD, FIRST, SECOND
from probes.pointer_subgoal_transfer import run as transfer
from tests.test_pointer_search import controller, load, teach


def search(reads, query, target, ops=OPS, *, depth=2, budget=64, known=()):
    view = SimpleNamespace(context=query)
    trials = (PointerPrediction(v, PointerPath(-i, (1,))) for i, v in enumerate(reads, 1))
    stats, fresh = Counter(), {}
    paths = list(derive(view, DiscoveryDemand("value", None, target, 1), trials, known,
                        ops, budget, depth, recursive_subgoals=True, stats=stats, fresh=fresh))
    return paths, stats, fresh


def learner(**control):
    options = DiscoveryConfig(operators=OPS, recursive_subgoals=True,
                              control=InternalControlConfig(**control))
    return controller(max_hops=1, evaluation="incremental", discovery=options)


class RecursiveSubgoalTests(unittest.TestCase):
    def test_opt_in_and_strict_type(self):
        self.assertFalse(DiscoveryConfig().recursive_subgoals)
        with self.assertRaises(TypeError):
            DiscoveryConfig(recursive_subgoals=1)

    def test_inverse_queries_lead_to_a_real_child_and_replayed_parent(self):
        for sign in (1, -1):
            for arm in ("recursive", "recursive_swap"):
                with self.subTest(sign=sign, arm=arm):
                    result = run(7, sign, arm, train=8, held=12)
                    self.assertTrue(result["reference_checked"])
                    self.assertEqual(result["first"], dict(proposed=1, first_hit=2,
                                     verified=3, admitted=3, correct_use=4))
                    step = result["steps"][0]
                    self.assertEqual(step["extra_attempts"], 0)
                    self.assertFalse(step["available"])
                    self.assertEqual(step["fresh_operands"], 1)
                    self.assertTrue(any(r["target"] == step["hidden"] and r["primary"] == step["y"]
                                        and r["op"] == ("add" if sign == 1 else "sub")
                                        and r["outcome"] == "match" for r in step["lookups"]))
                    self.assertEqual(step["joins"][-1]["value"], step["actual"])
                    self.assertEqual(result["frozen"]["normal"]["correct"], 12)
                    self.assertEqual(result["frozen"]["reverse_records"]["correct"], 12)
                    self.assertFalse(any(s["child_proposed"] or s["child_verified"]
                                         for s in result["steps"]))

    def test_depth_and_shared_budget_include_reconstruction(self):
        def product(depth, budget):
            return search([5, 7, 11], (2,), 770, ("mul",), depth=depth, budget=budget)

        self.assertFalse(product(2, 256)[0])
        paths, stats, fresh = product(3, 64)
        self.assertTrue(paths)
        self.assertEqual(formula_depth(paths[0].formula), 3)
        self.assertEqual(fresh[paths[0]], 2)
        self.assertEqual(stats["subgoal_joins"], 2)
        spent = stats["derive_work"]
        self.assertEqual(spent, sum(stats[k] for k in
                         ("root_lookups", "subgoal_lookups", "extra_matches", "subgoal_joins")))
        self.assertLess(spent, 64)
        for budget in (0, 1, 3, spent - 1):
            paths, counters, _ = product(3, budget)
            self.assertFalse(paths)
            self.assertLessEqual(counters["derive_work"], budget)

    def test_failed_search_rotates_to_late_operators(self):
        # With a fixed order the initial branches spend all 64 slots before
        # reaching the inner multiplication. A later fact gets a new start.
        row = transfer(7, True, OPS, "add", "mul")
        self.assertGreater(row["discovery"]["derive_exhausted"], 0)
        self.assertGreater(row["first_entry"], 1)
        self.assertEqual(row["held"]["correct"], 128)

    def test_a_wrong_hint_cannot_supply_the_final_operand(self):
        row = run(7, 1, "recursive_wrong_demo", train=9, held=8)
        step = row["steps"][3]
        self.assertEqual(step["prediction"], 9124)
        self.assertEqual(step["hidden"], 9188)
        self.assertEqual(step["fresh_operands"], 1)
        self.assertEqual(row["first"]["correct_use"], 7)
        self.assertEqual(row["frozen"]["normal"]["correct"], 8)

    def test_known_definitions_can_close_a_nested_goal_only_if_they_fit(self):
        # 11 * (7 * (13 + 2)). Only multiplication is enabled for new rules.
        prior = PointerPrediction(15, PointerPath(-3, (1,), formula=PointerFormula("add", -1)))
        args = ([11, 7], (2,), 1155, ("mul",))
        self.assertFalse(search(*args, known=(prior,), depth=2)[0])
        paths, _, fresh = search(*args, known=(prior,), depth=3)
        self.assertTrue(paths)
        self.assertTrue(all(p.formula.operand.formula.operand == prior.path for p in paths))
        self.assertTrue(all(fresh[p] == 1 for p in paths))

    def test_raw_terminals_degenerate_inverse_roundoff_and_type_isolation(self):
        for a, b, op, target in ((0, 0, "mul", 0), (False, False, "and", False),
                                 (True, True, "or", True), (7, 11, "mul", 77),
                                 (.1, .2, "add", .1 + .2)):
            with self.subTest(op=op, target=target):
                paths, stats, _ = search([a, b], (), target, (op,))
                self.assertEqual(len(paths), 1)
                self.assertEqual(stats["subgoal_lookups"], 0)
        self.assertFalse(search([.1, .2], (), .3, ("add",), depth=1)[0])
        self.assertFalse(search([1, 1], (1,), True, ("xor",))[0])
        paths, _, _ = search([True, True], (True,), True, ("xor",))
        self.assertTrue(paths)
        self.assertTrue(all(formula_depth(p.formula) == 2 for p in paths))

    def test_early_stop_and_failed_settlement_publish_no_partial_search(self):
        for budget in (0, 1):
            ctrl = learner(budget=budget)
            load(ctrl, ("a", 365), ("b", 6235))
            self.assertFalse(teach(ctrl, ("a", "b", 55), 2295850, -1))
            self.assertNotIn("derive_work", ctrl.rules.discovery_stats)

        ctrl = learner()
        load(ctrl, ("a", 365), ("b", 6235))
        ctx = ("a", "b", 55)
        ctrl.forecast(ctx, baseline=-1, learn=True, trace={})
        rules = ctrl.rules
        view = rules.pending[0]
        # Discovery must still use the frozen pre-feedback records.
        ctrl.focus(ctrl.remember_leaf(("unrelated", 0)))
        before = pickle.dumps((rules.discovery_state, rules.internal_control))
        with patch.object(InternalLedger, "append", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                ctrl.observe_result(ctx, 2295850)
        self.assertEqual(before, pickle.dumps((rules.discovery_state, rules.internal_control)))
        self.assertFalse(hasattr(view, "fresh_operands"))
        self.assertEqual(ctrl.observe_result(ctx, 2295850).proposed, (FIRST,))
        self.assertEqual(view.fresh_operands, {FIRST: 1})
        self.assertFalse(rules.evidence[FIRST].hits)
        self.assertNotIn(CHILD, rules.evidence)
        self.assertEqual(rules.discovery_stats["subgoal_joins"], 1)
        self.assertFalse(hasattr(rules.discovery_state.history[-1].view, "fresh_operands"))

    def test_reuse_new_subexpression_without_granting_it_a_vote_or_double_credit(self):
        ctrl, audit = learner(log_capacity=2), PointerLifecycle()
        for step in range(1, 9):
            a, b, d = ((step, j) for j in "abd")
            x, y, q, w = 200 + step, 7000 + 7 * step, 53 + step, 1200 + step
            rows, ctx, target = [(a, x), (b, y)], (a, b, q), x * (y + q)
            if step > 4:
                rows, ctx, target = [*rows, (d, w)], (d, a, b, q), w - (y + q)
            load(ctrl, *rows)
            result, view, _ = audit.learn(ctrl, ctx, -1, target)
            self.assertNotIn(CHILD, ctrl.rules.evidence)
            policy = ctrl.rules.internal_control
            self.assertAlmostEqual(sum(e.gain for e in policy.last + policy.credits),
                                   int(result.value == target))
            if step == 5:
                self.assertEqual(view.operand_parents[CHILD], FIRST)
                self.assertIn(SECOND, view.proposals)
                self.assertNotIn(SECOND, view.fresh_operands)
        self.assertEqual(result.path, SECOND)
        self.assertEqual(audit.counts["from_subgoal"], 1)
        self.assertEqual(audit.counts["from_embedded_operand"], 1)
        self.assertFalse(audit.counts["from_retained_definition"])
        self.assertEqual({c.step for c in policy.credits}, {1, 5, 7})
        self.assertEqual(len(policy.credits), len({(c.step, c.index) for c in policy.credits}))
