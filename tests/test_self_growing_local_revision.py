"""Local alternatives use the same evidence and leave the live rule alone."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing.kernel import BoundExpression
from core.self_growing.local_revision import LocalRevision, local_edits
from core.self_growing.operators import ExprNode, default_atomic_seed
from probes.self_growing.local_revision_audit import NAMES, cases, learn_source


X, Y = ExprNode("var", "x"), ExprNode("var", "y")


def bound(expr=X, **kwargs):
    return BoundExpression("original", expr, FactRef("test", 0).op("study", 0), **kwargs)


class LocalRevisionTests(unittest.TestCase):
    def test_one_occurrence_only_and_stable_budget(self):
        child = ExprNode("call", "mul", (X, Y))
        parent = ExprNode("call", "add", (child, child))
        ops = default_atomic_seed()
        edits = list(local_edits(parent, ("x", "y"), ops))
        change = next(e for e in edits if e.path == (0, 0))
        self.assertEqual(change.expression.args[0].args, (Y, Y))
        self.assertIs(change.expression.args[1], child)
        self.assertEqual(child.args, (X, Y))
        trial = LocalRevision(bound(parent), ("x", "y"), limit=4,
                              atomics=dict(reversed(list(ops.items()))))
        self.assertEqual(trial.edits, tuple(edits[:4]))
        self.assertTrue(trial.truncated)

    def test_identical_inputs_give_no_evidence_for_an_edit(self):
        study = LocalRevision(bound(), ("x", "y"), window=2, limit=1)
        study.fit(({"x": i, "y": i}, 0.) for i in range(6))
        change, = study.comparisons
        self.assertEqual((change.paired, change.changed, change.wins, change.losses), (6, 0, 0, 0))
        self.assertIsNone(study.selected)
        self.assertEqual(study.predict({"x": 1, "y": 0}), (1., False))

    def test_second_validation_block_can_veto_promotion(self):
        study = LocalRevision(bound(), ("x", "y"), window=2, limit=1)
        study.fit(({"x": 0, "y": 1}, actual) for actual in (1, 1, 1, 1, .25, .25))
        self.assertGreater(study.comparisons[0].paired_mean_gain, 0)
        self.assertIsNone(study.selected)
        self.assertEqual(study.predict({"x": 0, "y": 1}), (0., False))

    def test_promotion_and_recent_performance_are_separate(self):
        study = LocalRevision(bound(), ("x", "y"), window=2, limit=1)
        study.fit(({"x": 0, "y": 1}, actual) for actual in (1,) * 6 + (.25, .25))
        self.assertEqual(study.selected.recent_blocks, (1., -.5))
        self.assertEqual(study.selected.selection_score, .25)
        self.assertIn((6, "promoted"), [(e["step"], e["action"]) for e in study.events])

    def test_calibration_snapshot_and_fallback_for_invalid_alternative(self):
        source = bound(scale=2., bias=1.)
        ops = {"div": default_atomic_seed()["div"]}
        study = LocalRevision(source, ("x", "y"), window=2, atomics=ops)
        rows = [({"x": 8., "y": 2.}, 9.)] * 6
        study.fit(rows)
        source.scale = 99.
        self.assertEqual(study.predict({"x": 6., "y": 2.}), (7., True))
        for invalid in ({"x": 6.}, {"x": 6., "y": 0.}, {"x": 6., "y": float("nan")}):
            self.assertEqual(study.predict(invalid), (13., False))
        incomplete = LocalRevision(bound(), ("x", "y"), window=2, atomics=ops)
        incomplete.fit([({"x": 4., "y": 2.}, 2.)] * 5 + [({"x": 4., "y": 0.}, 4.)])
        partial = next(c for c in incomplete.comparisons if c.edit.expression.format() == "div(x, y)")
        self.assertEqual((partial.paired, partial.paired_mean_gain), (5, 2.))
        self.assertIsNone(partial.selection_score)

    def test_layout_and_finite_chronological_evidence_required(self):
        for names in (("x", "x"), ("x", "accept"), ("y",)):
            with self.assertRaises(ValueError):
                LocalRevision(bound(), names)
        study = LocalRevision(bound(), ("x", "y"), window=2)
        rows = [({"x": 1., "y": 2.}, 2.)] * 6
        with self.assertRaises(RuntimeError):
            study.follow_up()
        with self.assertRaises(ValueError):
            study.fit(rows[:5])
        with self.assertRaises(ValueError):
            study.fit(rows + [({"x": 0., "y": 1.}, float("inf"))])
        study.fit(iter(rows))
        with self.assertRaises(RuntimeError):
            study.fit(rows)

    def test_follow_up_uses_the_previous_decision_as_both_comparators(self):
        study = LocalRevision(bound(), ("x", "y"), window=2, limit=1)
        study.fit(({"x": i, "y": i + 1}, i + 1) for i in range(6))
        later = [({"x": i, "y": i + 1}, i + 1) for i in range(6, 12)]
        for reuse in (False, True):
            branch = study.follow_up(reuse_edit=reuse).fit(later)
            self.assertEqual(branch.anchor, Y if reuse else X)
            self.assertEqual(branch.baseline({"x": 0., "y": 3.}), 3.)
            self.assertIsNone(branch.selected)
            self.assertEqual(branch.predict({"x": 0., "y": 3.}), (3., False))
        self.assertEqual(study.predict({"x": 0., "y": 3.}), (3., True))

    def test_second_edit_preserves_product_and_repairs_two_changes(self):
        runtime, source = learn_source()
        learning, testing, later = np.random.SeedSequence(2001).spawn(3)
        rows, tasks = cases(learning, 80)
        new, more = cases(later, 80)
        study = LocalRevision(source, NAMES, atomics=runtime.atomics)
        study.fit(zip(rows, tasks["two_changes"], strict=True))
        product = source.expr.args[0]
        self.assertEqual(study.selected.edit.kind, "extend")
        reuse = study.follow_up(limit=len(study.edits))
        original = study.follow_up(reuse_edit=False, limit=len(reuse.edits))
        self.assertEqual(len(reuse.edits), len(original.edits))
        for branch in (reuse, original):
            branch.fit(zip(new, more["two_changes"], strict=True))
        self.assertEqual(reuse.selected.edit.kind, "bypass")
        self.assertIs(reuse.selected.edit.expression.args[0], product)
        held, answers = cases(testing, 96)
        for inputs, actual in zip(held, answers["two_changes"], strict=True):
            self.assertEqual(reuse.baseline(inputs), original.baseline(inputs))
            self.assertAlmostEqual(reuse.predict(inputs)[0], actual)

    def test_learned_source_and_guard_retry_on_new_evidence(self):
        runtime, source = learn_source()
        before = replace(source)
        learning, testing = np.random.SeedSequence(1004).spawn(2)
        rows, tasks = cases(learning, 80)
        held, answers = cases(testing, 96)
        for name in ("unchanged", "rebind", "operator", "extend", "conditional"):
            study = LocalRevision(source, NAMES, atomics=runtime.atomics,
                                  lifted_ops=runtime.store.op_pool.operators)
            study.fit(zip(rows, tasks[name], strict=True))
            if name == "unchanged":
                self.assertIsNone(study.selected)
            elif name == "conditional":
                self.assertEqual(study.condition, ("select", ("le", "x4", 0.), "baseline", "accept"))
                actions = [(e["step"], e["action"]) for e in study.events]
                self.assertIn((48, "rejected"), actions)
                self.assertIn((80, "promoted"), actions)
            else:
                self.assertEqual(study.selected.edit.kind, name)
            for inputs, actual in zip(held, answers[name], strict=True):
                pred, changed = study.predict(inputs)
                self.assertAlmostEqual(pred, actual)
                if name == "conditional":
                    self.assertEqual(changed, inputs["x4"] > 0)
        self.assertEqual(source, before)


if __name__ == "__main__":
    unittest.main()
