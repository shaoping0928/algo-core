import unittest

from core.arch import (
    DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController,
)
from probes.pointer_operand_reuse import CHILD, FIRST, SECOND, _samples, run
from tests.test_pointer_search import controller, load, teach


class PointerOperandReuseTests(unittest.TestCase):
    def test_second_parent_uses_child_without_reauthorizing_it(self):
        for control in (False, True):
            with self.subTest(control=control):
                result = run(7, control=control, scenario="reuse", held=12)
                self.assertTrue(result["first_verified"])
                self.assertFalse(result["child_verified"])
                self.assertEqual((result["proposed"], result["authorized"], result["correct"]),
                                 (1, 3, 4))
                for row in result["trace"]:
                    self.assertFalse(row["child_verified"] or row["child_used"] or row["child_admitted"])
                self.assertEqual([r["hits"] for r in result["trace"][:3]], [0, 1, 2])
                for phase in ("after_three", "final", "retention"):
                    self.assertEqual(result[phase]["correct"], 12)

    def test_a_trial_without_verified_support_cannot_seed_composition(self):
        for control in (False, True):
            with self.subTest(control=control):
                result = run(7, control=control, scenario="unverified", held=12)
                self.assertFalse(result["child_verified"])
                self.assertFalse(result["first_verified"])
                self.assertIsNone(result["proposed"])
                self.assertIsNone(result["authorized"])
                self.assertEqual(result["final"]["abstain"], 12)

    def test_evicted_child_can_be_reused_only_from_frozen_memory(self):
        model = ReferenceRuleController(max_rules=2, path_search=PointerSearchConfig(
            max_hops=1, min_precision=.75, evaluation="incremental",
            discovery=DiscoveryConfig(operators=("add", "sub", "mul"), reserve=0,
                                      control=InternalControlConfig())))
        child, first, second, _, _ = _samples(7, 1)
        for rows, ctx, target in child + first:
            load(model, *rows)
            teach(model, ctx, target, -1)
        load(model, ("new", 42))
        teach(model, ("new",), 42, -1)
        self.assertNotIn(CHILD, model.rules.evidence)
        self.assertTrue(model.rules.verified(FIRST))

        rows, ctx, target = second[0]
        # The first parent can read both operands only in the second issue.
        old_anchor = (ctx[1], 150)
        load(model, rows[0], old_anchor)
        model.forecast(ctx, baseline=-1, learn=True)
        model.focus(model.group([model.tree.focus_id, model.remember_leaf(rows[1])]))
        self.assertNotIn(SECOND, model.observe_result(ctx, target).proposed)

        load(model, *rows, old_anchor)
        answer = model.forecast(ctx, baseline=-1, learn=True)
        self.assertEqual(answer.path, FIRST)
        model.focus(model.remember_leaf(("unrelated", 5)))
        self.assertIn(SECOND, model.observe_result(ctx, target).proposed)
        self.assertEqual(model.rules.evidence[SECOND].hits, 0)
        self.assertNotIn(CHILD, model.rules.evidence)

    def test_reuse_from_grandparent_locks_only_the_required_subexpression(self):
        model = controller(max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
            operators=("add", "mul", "sub"), depth=3, control=InternalControlConfig(log_capacity=4)))
        for i in range(1, 16):
            x, y, q, w, h = 100 + i, 4000 + 7 * i, 3 * i, 2200 + i, 3300 + i
            a, b, d, e = ((i, s) for s in "abde")
            if i <= 3:
                load(model, (b, y))
                ctx, target = (b, q), y + q
            elif i <= 7:
                load(model, (a, x), (b, y))
                ctx, target = (a, b, q), x * (y + q)
            elif i <= 11:
                load(model, (d, w), (a, x), (b, y))
                ctx, target = (d, a, b, q), w - x * (y + q)
            else:
                load(model, (e, h), (b, y))
                ctx, target = (e, None, None, None, b, q), h - (y + q)
            teach(model, ctx, target, baseline=-1)
            if i == 11:
                self.assertFalse(model.rules.verified(CHILD))
                self.assertFalse(model.rules.verified(FIRST))
                self.assertEqual({c.step for c in model.rules.internal_control.credits},
                                 {1, 3, 4, 6, 8, 10})
        # The fourth formula uses the addition, not the intervening product
        # or subtraction. Their origins must not receive this prediction's gain.
        policy = model.rules.internal_control
        self.assertEqual({c.step for c in policy.credits}, {1, 3, 12, 14})
        self.assertAlmostEqual(sum(e.gain for e in policy.last + policy.credits), 1)

    def test_two_parents_share_signed_credit_with_child_only_after_use(self):
        model = controller(max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
            operators=("add", "mul", "sub"), control=InternalControlConfig(log_capacity=4)))
        for step in range(1, 13):
            x, y, q = 100 + step, 4000 + 7 * step, 3 * step
            a, b = (step, "a"), (step, "b")
            if step <= 3:
                load(model, (b, y))
                ctx, value = (b, q), y + q
            else:
                load(model, (a, x), (b, y))
                if step <= 7:
                    ctx, value = (a, b, q), x * (y + q)
                else:
                    ctx, value = (a, None, b, q), x - (y + q)
            # The twelfth trial is a counterexample where the baseline was right.
            teach(model, ctx, -1 if step == 12 else value, baseline=-1)
            policy = model.rules.internal_control
            credits = policy.credits
            if step not in (7, 11, 12):
                self.assertFalse(credits)
                continue
            sign = -1 if step == 12 else 1
            birth = 4 if step == 7 else 8
            origins = {(c.step, c.action) for c in credits}
            self.assertIn((birth, "derive"), origins)
            self.assertIn((1, "derive"), origins)
            self.assertIn((3, "validate"), origins)
            self.assertEqual(len({(c.step, c.index) for c in credits}), len(credits))
            self.assertTrue(all(c.step < step and c.gain * sign > 0 for c in credits))
            self.assertAlmostEqual(sum(e.gain for e in policy.last + credits), sign)

        # Both parents now vote for 210. Removing either alone preserves the
        # answer, whereas removing their common operand loses both votes.
        load(model, ("c", 315), ("a", 2), ("b", 100))
        teach(model, ("c", "a", "b", 5), 210, -1)
        policy = model.rules.internal_control
        self.assertCountEqual([(c.step, c.action) for c in policy.credits],
                              [(1, "recall"), (1, "derive"), (3, "validate")])
        self.assertAlmostEqual(sum(e.gain for e in policy.last + policy.credits), 1)
