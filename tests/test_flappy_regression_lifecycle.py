"""Small, deterministic checks for the read-only regression instruments."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from core.arch import BoundaryLiteral, BoundaryRule, BoundaryRuleSet
from core.arch.world import make_flappy_env
from probes.flappy_lifecycle_view import build_view
from probes.flappy_regression_lifecycle import (
    Ledger, change, evidence, literal_key, replace_attr, splits,
)
from probes.flappy_rule_replay import coverage, fork


class FlappyRegressionLifecycleTests(unittest.TestCase):
    def test_rule_key_uses_physical_columns_and_preserves_close_thresholds(self):
        def key(dim, cutoff, cols):
            r = BoundaryRule((BoundaryLiteral(dim, True, "<", cutoff),), 2, 2, 0)
            return literal_key(r, cols)
        original = key(1, .1737937, [3, 8])
        self.assertEqual(original, key(0, .1737937, [8, 3]))
        self.assertNotEqual(original, key(0, .1739339, [8, 3]))

    def test_old_layout_reset_is_not_a_credit_rejection(self):
        self.assertEqual(change("active", "active", reset=True)[0], "relearned")
        self.assertEqual(change("active", "active")[0], "retained")
        self.assertIn("特征列", change("active", None, reset=True)[1])
        self.assertEqual(change(None, "active", derived=True)[0], "refined")
        self.assertEqual(change("decayed", "active")[0], "revived")

    def test_dormant_identity_is_not_converted_twice(self):
        ledger = Ledger(["A", "B", "C"], [2])
        bank = BoundaryRuleSet()
        bank.rules_ = [BoundaryRule((BoundaryLiteral(0, False, ">", 1.),), 2, 2, 0)]
        target = SimpleNamespace(xs=np.array([[0., 1., 2.], [0., 2., 3.]]), pains=np.ones(2))
        def update(cols):
            return ledger.update({"boundary": bank}, cols, target, [], False)[0]
        first = update([2])
        bank.remap([2], [1])
        sleeping = update([1])
        self.assertEqual(sleeping["event"], "suspended")
        self.assertEqual(sleeping["credit"], first["credit"])
        bank.remap([1], [1, 2])
        back = update([1, 2])
        self.assertEqual(back["id"], first["id"])
        self.assertEqual(back["event"], "restored")
        self.assertEqual(back["expr"], "C > 1")

    def test_false_steps_keep_original_address_after_label_filter(self):
        key = [(0, True, ">", .5)]
        out = evidence(key, {0:np.array([.5, -.8, .7])}, np.array([1., 0., 1.]),
                       row_ids=np.array([11, 12, 18]))
        self.assertEqual(out, dict(tp=1, fp=1, tn=0, fn=1, false_steps=[12]))
        self.assertIsNone(evidence(key, {}, np.ones(3)))

    def test_coverage_does_not_double_count_overlap(self):
        def rule(ident, state, cutoff):
            return dict(id=ident, kind="boundary", state=state,
                        literals=[(5, False, ">", cutoff)], replay={"tp":2, "fp":0})
        values = np.array([[0.], [2.], [3.]])
        rules = [rule("B01", "absent", 1.), rule("B02", "active", 1.1),
                 rule("B03", "active", 1.2)]
        out = coverage(rules, values, np.array([False, True, True]), [5])
        self.assertEqual(out["B01"]["covered"], 2)
        self.assertEqual(out["B01"]["alternatives"], {"B02":2, "B03":2})

    def test_snapshot_split_counts_ignore_leaves_and_fold_magnitudes(self):
        packed = (None, np.array([0, 3, 0, 0]), None, np.array([1, 2, 2, 3]),
                  np.array([3, 3, 2, 3]), None, 3)
        self.assertEqual(splits(packed, [10, 20]), {10:1, 20:1})

    def test_delayed_fork_never_advances_the_live_world(self):
        env = make_flappy_env(max_t=2000, lag=3)(0)
        env.reset()
        self.assertEqual(fork(env, "000000")["divergence"], 4)
        self.assertEqual(env.world.t, 0)
        self.assertIsNone(fork(env, "00")["divergence"])

    def test_override_restores_method_on_error(self):
        class Target:
            def call(self):
                return 1
        obj = Target()
        with self.assertRaises(ValueError):
            with replace_attr(obj, "call", lambda: 2):
                self.assertEqual(obj.call(), 2)
                raise ValueError
        self.assertNotIn("call", vars(obj))
        self.assertEqual(obj.call(), 1)

    def test_html_is_self_contained_with_only_verified_short_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                build_view(folder)
            record = dict(ref="e7df1a1", mode="base", seed=1, rounds=[dict(round=1, label="</script>")])
            (folder/"trace_e7df1a1_base_1.json").write_text(json.dumps(record), encoding="utf8")
            page = build_view(folder).read_text(encoding="utf8")
            self.assertIn(r"\u003c/script>", page)
            self.assertNotIn("<script src=", page)
