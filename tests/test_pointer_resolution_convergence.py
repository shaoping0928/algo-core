from dataclasses import replace
import pickle
import unittest

from core.arch import PointerPath, PointerSearchConfig, ReferenceRuleController
from core.arch.derived_pointer import PointerFormula


ROWS = (("a", "b"), ("a", "c"), ("b", "k"), ("c", "k"), ("k", 9))
PATH = PointerPath(-1, (1, 1, 1))


def load(model, rows):
    model.begin_episode()
    leaves = [model.remember_leaf(row) for row in rows]
    model.focus(model.group(leaves))
    return leaves


def snapshot(rows=ROWS, context=("a",), *, enabled=True, **config):
    model = ReferenceRuleController(path_search=PointerSearchConfig(
        merge_convergent=enabled, **config))
    load(model, rows)
    model.forecast(context, learn=True)
    return model.rules.pending[0]


class PointerConvergenceTests(unittest.TestCase):
    def test_one_endpoint_has_two_sources_and_one_trial_per_fact(self):
        model = ReferenceRuleController(path_search=PointerSearchConfig(
            merge_convergent=True, max_hops=3, min_confirmations=2))
        for i in range(3):
            leaves = load(model, ROWS)
            forecast = model.forecast(("a",), learn=True)
            self.assertIsNone(forecast.path)
            model.observe_result(("a",), 9, prediction=forecast.value, rule=forecast.path)
            self.assertEqual(model.rules.evidence[PATH].hits, i)
            self.assertEqual(model.rules.verified(PATH), i == 2)
        saved = pickle.dumps(model.rules)
        result = model.forecast(("a",))
        self.assertEqual((result.value, result.path), (9, PATH))
        self.assertEqual(result.trace, result.routes[0])
        self.assertEqual([[edge.record for edge in route] for route in result.routes],
                         [[leaves[0], leaves[2], leaves[4]], [leaves[1], leaves[3], leaves[4]]])
        self.assertEqual(pickle.dumps(model.rules), saved)

    def test_equal_values_do_not_merge_distinct_slots(self):
        for ends in ((("k", 9), ("k", 9)), (("k", 9), ("k", 10)), (("k", 9, "k", 9),)):
            with self.subTest(ends=ends):
                self.assertIsNone(snapshot(ROWS[:-1] + ends).resolve(PATH))

    def test_truncation_abstains_before_merging_and_keeps_cycle_checks(self):
        self.assertEqual(snapshot(resolve_width=2).resolve(PATH).value, 9)
        for config in (dict(resolve_width=1), dict(max_nodes=4), dict(max_tokens=9)):
            self.assertIsNone(snapshot(**config).resolve(PATH))
        # Both paths reach k, but the last read would revisit b on one route.
        # Merging at the intermediate join could keep the wrong prefix.
        for rows in (ROWS, ROWS[::-1]):
            trial = snapshot(tuple(("k", "b") if r[0] == "k" else r for r in rows)).resolve(PATH)
            self.assertEqual((trial.value, len(trial.routes)), ("b", 1))

    def test_alignment_and_guards_do_not_depend_on_record_order(self):
        prefix = (("a", "b", "x"), ("a", "c", "y"))
        path = replace(PATH, query_offset=-2)
        for order in (prefix, prefix[::-1]):
            view = snapshot(order + ROWS[2:], ("a", "x"))
            trial = view.resolve(path)
            self.assertEqual(len(trial.routes), 2)
            self.assertFalse(view.context_matches(trial))
            guarded = view.resolve(replace(path, guards=((0, -1, 2),)))
            self.assertEqual(len(guarded.routes), 1)
            self.assertTrue(view.context_matches(guarded))

    def test_formula_capture_and_terminal_substitution_share_the_same_slot(self):
        path = replace(PATH, query_offset=-2)
        plus = replace(path, formula=PointerFormula("add", -1))
        root = replace(path, formula=PointerFormula("sub", path, primary=plus))
        for rows in (ROWS, ROWS[::-1]):
            view = snapshot(rows + (("h", 11),), ("a", 2))
            view.prepare_operands([root])
            trial = view.resolve(root)
            self.assertEqual(trial.value, 2)
            self.assertEqual(len(trial.routes), 2)
            self.assertEqual(view._collecting[plus].routes, trial.routes)
            self.assertEqual(view._collecting[path].routes, trial.routes)
            captured = dict(view._collecting)
            # (slot + 2) - slot stays 2 for both eligible final records.
            self.assertEqual(view.terminal_pool(trial), (2, 2))
            self.assertEqual(view._collecting, captured)

    def test_opt_in_and_checkpoints_without_new_fields_remain_strict(self):
        self.assertFalse(PointerSearchConfig().merge_convergent)
        with self.assertRaises(ValueError):
            PointerSearchConfig(merge_convergent=1)
        old = snapshot(enabled=False)
        self.assertIsNone(old.resolve(PATH))
        vars(old).pop("merge_convergent")
        self.assertIsNone(pickle.loads(pickle.dumps(old)).resolve(PATH))
        old_trial = snapshot(ROWS[::2]).resolve(PATH)
        vars(old_trial).pop("additional_traces")
        self.assertEqual(pickle.loads(pickle.dumps(old_trial)).routes, (old_trial.trace,))
