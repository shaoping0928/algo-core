"""Causal qualification, argument binding and transfer into residual search."""
from numbers import Real
import pickle
from random import Random
import unittest

from core.arch import ResidualRuleSearch, TransitionOperatorConfig
from core.arch.transition_operators import TransitionExpression


class TransitionOperatorTests(unittest.TestCase):
    def setUp(self):
        self.rng = Random(2201)
        self.model = ResidualRuleSearch(
            window=12, width=6, interval=12, trials=3, confirmations=4, capacity=16,
            operator_config=TransitionOperatorConfig())
        self.bank = self.model.operator_bank

    def row(self):
        return tuple(self.rng.uniform(.5, 1.5) for _ in range(4))

    @staticmethod
    def source(x):
        return (x[0] + x[1]) * x[2]

    @staticmethod
    def transfer(x):
        return (x[1] + x[2]) * x[3] + x[0]

    def train_until(self, step):
        while self.model.clock < step:
            x = self.row()
            self.model.predict(x, 0., learn=True)
            self.model.settle(self.source(x) if self.model.clock < 60 else self.transfer(x))

    def parent(self):
        return next(r for r in self.model.library.macro_rules()
                    if r.metadata["expression"] == "add(mul(add(x1,x2),x3),x0)")

    def test_thresholds_need_support_positive_rate_and_net_benefit(self):
        cfg = TransitionOperatorConfig()
        self.assertFalse(cfg.qualifies([1.] * 7))
        self.assertFalse(cfg.qualifies([1.] * 7 + [0.] * 3))
        self.assertFalse(cfg.qualifies([1.] * 8 + [-8.]))
        self.assertFalse(cfg.qualifies([1.] * 8 + [float("inf")]))
        self.assertTrue(cfg.qualifies([1.] * 8 + [0.] * 2))
        for kwargs in (dict(window=7), dict(min_uses=True), dict(capacity=0),
                       dict(min_positive_rate=1.1), dict(min_mean_gain=float("nan")),
                       dict(proposals=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TransitionOperatorConfig(**kwargs)

    def test_only_later_selected_predictions_earn_credit(self):
        self.train_until(36)
        self.assertTrue(self.model.active())
        self.assertEqual(self.bank.stats["uses"], 0)
        self.train_until(43)
        self.assertFalse(self.bank.operators())
        snapshot = pickle.dumps(self.bank)
        for _ in range(50):
            x = self.row()
            self.assertEqual(self.model.predict(x, 0.), self.source(x))
        self.model.predict(x, 0., learn=True)
        with self.assertRaises(ValueError):
            self.model.settle(float("inf"))
        self.assertEqual(snapshot, pickle.dumps(self.bank))
        self.model.settle(self.source(x))
        op, = self.bank.operators()
        self.assertEqual((op.since, op.uses, op.positive_rate), (44, 8, 1.))
        self.assertFalse(list(self.bank.bindings(44, {"x0": [1.]}, 3)))
        with self.assertRaises(RuntimeError):
            self.model.settle(self.source(x))
        self.assertEqual(self.bank.operators(), (op,))

    def test_disuse_ages_out_even_with_an_accurate_definition(self):
        self.train_until(44)
        for _ in range(32):
            x = self.row()
            self.model.predict(x, self.source(x), learn=True)
            self.model.settle(self.source(x))
        self.assertEqual(self.bank.stats["uses"], 8)
        self.assertFalse(self.bank.operators())
        self.assertEqual(self.bank.stats["withdrawn"], 1)

    def test_boolean_prediction_can_improve_over_equal_numeric_baseline(self):
        model = ResidualRuleSearch(
            window=4, interval=4, confirmations=2, trials=1,
            operator_config=TransitionOperatorConfig(min_uses=2))
        for _ in range(16):
            model.predict([True], 1, learn=True)
            model.settle(True)
        op, = model.operator_bank.operators()
        self.assertEqual(op.slots, (("x0", bool),))
        self.assertEqual(op.uses, 4)

    def test_quick_screen_preserves_operator_source_but_not_trial_credit(self):
        self.model = ResidualRuleSearch(
            window=12, width=6, interval=12, trials=3, confirmations=4, capacity=16,
            quick_screen=True, operator_config=TransitionOperatorConfig())
        self.train_until(92)
        event = next(e for e in self.model.events if e.get("screen") == "issued"
                     and e.get("transition_operators"))
        call, = event["transition_operators"]
        self.assertTrue(call["pinned"])
        rule = next(r for r in self.model.library.macro_rules()
                    if r.metadata["expression"] == event["expression"])
        self.assertEqual(self.model.library.evidence_for(rule.rule_id).tries, 0)
        self.assertEqual((rule.steps[0].rule_id, rule.steps[0].version), call["source"])

    def test_rebinding_preserves_repeated_parameters_and_literals(self):
        op = TransitionExpression(
            ("parent", 1), 0, ("select", ("eq", "x0", "$1"),
                               ("add", "x1", 2.), ("sub", "baseline", "x0")),
            (("x0", Real), ("x1", Real)), Real, 9, 8, 1., 1.)
        self.assertEqual(op.bind(("x1", "x0")),
                         ("select", ("eq", "x1", "$1"), ("add", "x0", 2.),
                          ("sub", "baseline", "x1")))
        with self.assertRaises(ValueError):
            op.bind(("x0",))

    def test_binding_uses_compatible_inputs_and_charges_expansion(self):
        self.train_until(44)
        oversized = "x1"
        for _ in range(8):
            oversized = ("add", oversized, "x2")
        columns = {"x0": [True], "x1": [1.], "x2": [1., False], oversized: [3.]}
        calls = list(self.bank.bindings(45, columns, 2))
        self.assertTrue(calls)
        self.assertEqual(self.bank.stats["binding_attempts"], self.bank.config.proposals)
        for term, (_, args) in calls:
            self.assertEqual(args, ("x1", "x1", "x1"))
            self.assertEqual(term, ("mul", ("add", "x1", "x1"), "x1"))

    def test_new_rule_calls_frozen_child_and_must_pass_both_blocks(self):
        self.train_until(72)
        parent = self.parent()
        call, = parent.metadata["transition_operators"]
        self.assertEqual(call["since"], 44)
        self.assertTrue(call["pinned"])
        child, addition = parent.steps
        self.assertEqual((child.rule_id, child.version), call["source"])
        self.assertEqual(child.inputs, {"x0": "x1", "x1": "x2", "x2": "x3"})
        self.assertEqual(addition.rule_id, "add")
        self.assertEqual(self.model.library.evidence_for(parent.rule_id).tries, 0)
        self.train_until(95)
        self.assertEqual(parent.status, "candidate")
        self.train_until(96)
        self.assertEqual(parent.status, "active")
        self.assertEqual(self.bank.stats["validated"], 1)
        frozen = pickle.loads(pickle.dumps(self.model))
        for _ in range(32):
            x = self.row()
            self.assertEqual(frozen.predict(x, 0.), self.transfer(x))
        # Eight *new* wins qualify the composite itself. Its internal child
        # has not collected a second vote for any of those calls.
        self.train_until(104)
        by_source = {op.source: op for op in self.bank.operators()}
        new = by_source[parent.rule_id, parent.version]
        self.assertEqual((new.since, new.uses), (104, 8))
        self.assertEqual(by_source[call["source"]].uses, 24)
        self.train_until(129)
        remaining, = self.bank.operators()
        self.assertEqual(remaining.source, new.source)
        self.assertEqual(self.model.predict(x, 0.), self.transfer(x))

    def test_refit_invalidates_the_pending_parent_trial(self):
        self.train_until(84)
        parent = self.parent()
        self.model.archive.revision += 1
        self.bank.clear()
        self.train_until(96)
        self.assertEqual(parent.status, "retired")
        self.assertEqual(self.bank.stats["validated"], 0)
