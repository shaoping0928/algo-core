"""Reuse an embedded definition when its old parent cannot run."""
import pickle
import unittest
from unittest.mock import patch

from core.arch import DiscoveryConfig, InternalControlConfig
from core.arch.internal_ledger import InternalLedger
from probes.pointer_intermediate_trace import OPS
from probes.pointer_operand_reuse import CHILD, FIRST, SECOND
from tests.test_pointer_search import controller, load, teach


def _parent(*, horizon=8, count=4):
    options = DiscoveryConfig(
        operators=OPS, recursive_subgoals=True, branch_composition=True,
        operand_horizon=horizon, operand_capacity=8, control=InternalControlConfig(log_capacity=2),
    )
    model = controller(max_hops=1, evaluation="incremental", discovery=options)
    for i in range(1, count + 1):
        a, b = (i, "a"), (i, "b")
        x, y, q = 200 + i, 7000 + 7 * i, 53 + i
        load(model, (a, x), (b, y))
        teach(model, (a, b, q), x * (y + q), baseline=-1)
    return model


def _transfer(i):
    # Keep both original records but make the old multiplication's anchor
    # unresolvable. Only the nested addition can supply the missing operand.
    a, b, d = ((i, key) for key in "abd")
    x, y, q, w = 200 + i, 7000 + 7 * i, 53 + i, 1200 + i
    return ((a, x), (b, y), (d, w)), (d, (i, "missing"), b, q), w - (y + q)


class PointerConceptRecallTests(unittest.TestCase):
    def test_reuse_and_rediscovery_predict_alike_but_have_different_sources(self):
        # At horizon 1 the original definition expires before the new
        # combination first votes. Its locked discovery source must survive.
        for horizon in (0, 1, 8):
            with self.subTest(horizon=horizon):
                model = _parent(horizon=horizon)
                rules = model.rules
                self.assertTrue(rules.verified(FIRST))
                for i in range(5, 9):
                    rows, ctx, target = _transfer(i)
                    load(model, *rows)
                    trace = {}
                    answer = model.forecast(ctx, baseline=-1, learn=True, trace=trace)
                    view, _, _, trials = rules.pending
                    self.assertNotIn(FIRST, trials)
                    self.assertNotIn(CHILD, trials)
                    self.assertNotIn(CHILD, [v.path for v in trace["votes"]])
                    model.observe_result(ctx, target)
                    self.assertNotIn(CHILD, rules.evidence)
                    if i == 5:
                        self.assertIn(SECOND, view.proposals)
                        self.assertEqual(SECOND in view.fresh_operands, horizon == 0)
                        self.assertEqual(rules.evidence[SECOND].hits, 0)
                    if i < 8:
                        self.assertFalse(rules.internal_control.credits)
                self.assertEqual((answer.path, answer.value), (SECOND, target))
                policy = rules.internal_control
                sources = {(c.step, c.action) for c in policy.credits}
                self.assertEqual((1, "derive") in sources, bool(horizon))
                self.assertIn((5, "derive"), sources)
                self.assertIn((7, "validate"), sources)
                self.assertEqual(len(sources), len(policy.credits))
                self.assertAlmostEqual(sum(c.gain for c in policy.last + policy.credits), 1)

    def test_unverified_parent_or_expired_definition_requires_fresh_search(self):
        for count, gap in ((2, 0), (4, 2)):
            with self.subTest(count=count, gap=gap):
                model = _parent(horizon=2, count=count)
                self.assertEqual(model.rules.verified(FIRST), count == 4)
                for i in range(gap):
                    # An unrelated settled fact advances time without
                    # executing either the original parent or the addition.
                    load(model, (("idle", i), 17))
                    teach(model, (("idle", i),), 0, baseline=0)
                rows, ctx, target = _transfer(20)
                load(model, *rows)
                model.forecast(ctx, baseline=-1, learn=True, trace={})
                view = model.rules.pending[0]
                model.observe_result(ctx, target)
                self.assertIn(SECOND, view.proposals)
                self.assertIn(SECOND, view.fresh_operands)

    def test_frozen_reads_and_failed_settlement_do_not_spend_the_last_use(self):
        model = pickle.loads(pickle.dumps(_parent(horizon=1)))
        rules = model.rules
        before = pickle.dumps(rules)
        for i in range(10, 14):
            rows, ctx, _ = _transfer(i)
            load(model, *rows)
            self.assertIsNone(model.forecast(ctx, baseline=-1).path)
        self.assertEqual(before, pickle.dumps(rules))

        rows, ctx, target = _transfer(14)
        load(model, *rows)
        model.forecast(ctx, baseline=-1, learn=True, trace={})
        view = rules.pending[0]
        # The new focus must not change the already issued operand values.
        model.focus(model.remember_leaf((ctx[-2], 0)))
        before = pickle.dumps((rules.discovery_state, rules.internal_control))
        with patch.object(InternalLedger, "append", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                model.observe_result(ctx, target)
        self.assertEqual(before, pickle.dumps((rules.discovery_state, rules.internal_control)))
        self.assertIn(SECOND, model.observe_result(ctx, target).proposed)
        self.assertNotIn(SECOND, view.fresh_operands)
        self.assertEqual(rules.evidence[SECOND].hits, 0)

    def test_remembered_definition_never_supplies_a_missing_value(self):
        model = _parent()
        rows, ctx, target = _transfer(5)
        load(model, rows[0], rows[2])
        model.forecast(ctx, baseline=-1, learn=True)
        # Adding the needed record after the forecast cannot repair this case.
        model.focus(model.group([model.tree.focus_id, model.remember_leaf(rows[1])]))
        self.assertNotIn(SECOND, model.observe_result(ctx, target).proposed)
