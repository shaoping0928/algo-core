import unittest
from itertools import product
from math import sqrt

from core.arch import EdgeBank, ResidualRuleSearch
from probes.residual_search_probe import association, logic, score, trajectory, tree_of


class ResidualSearchTests(unittest.TestCase):
    @staticmethod
    def propose_copy(learner, column):
        expr = ("copy", column)
        rule = learner._compile(expr)
        learner.expressions[rule.rule_id] = expr
        return rule

    def test_challenger_must_beat_the_baseline_in_each_window(self):
        for outlier in (15, 31):
            with self.subTest(outlier=outlier):
                learner = ResidualRuleSearch(window=16, interval=1000)
                incumbent = self.propose_copy(learner, "x0")
                for _ in range(32):
                    learner.predict((1., 0.), 0., learn=True)
                    learner.settle(1.)
                self.assertEqual(incumbent.status, "active")
                challenger = self.propose_copy(learner, "x1")
                # The challenger beats the selected forecast by .01 on
                # every step, even after the incumbent retires. Its loss
                # on the outlier alone exceeds the window's baseline loss.
                for i in range(32):
                    if i < outlier:
                        x = (.9, 1.)
                    elif i == outlier:
                        x = (6., 1. + sqrt(24.99))
                    else:
                        x = (0., 1. - sqrt(.99))
                    prediction = learner.predict(x, 0., learn=True)
                    self.assertAlmostEqual((prediction - 1.)**2 - (x[1] - 1.)**2, .01)
                    learner.settle(1.)
                self.assertEqual(challenger.status, "retired")
                self.assertFalse(learner.active())

    def test_small_positive_window_survives_disparate_gain_scales(self):
        for targets in ((1., 1e-10), (1e-10, 1.)):
            with self.subTest(targets=targets):
                learner = ResidualRuleSearch(window=16, interval=1000)
                rule = self.propose_copy(learner, "x0")
                for target in targets:
                    for _ in range(16):
                        learner.predict((target,), 0., learn=True)
                        learner.settle(target)
                self.assertEqual(rule.status, "active")

    @staticmethod
    def learn_with_associations(width, target):
        bank = EdgeBank()
        for i in range(3):
            bank.observe_association(i, 99)
        learner = ResidualRuleSearch(window=8, interval=8, width=width, trials=3, confirmations=2)
        learner.bind_associations(bank, (0, 1, 2), 99)
        for block in range(6):
            for x, y, z in product((4., 6.), (.85, 1.15), (1., -1.)):
                learner.predict((x, y, z), 0., learn=True)
                learner.settle(x if block < 3 else target(x, y, z))
        return learner

    def test_graph_support_does_not_displace_verified_operands(self):
        for width, target in ((1, lambda x, y, z: x + .17*x + .083),
                              (2, lambda x, y, z: x + .17*y + .083),
                              (2, lambda x, y, z: x*y)):
            with self.subTest(width=width, target=target):
                learner = self.learn_with_associations(width, target)
                self.assertGreaterEqual(sum(v > 0 for v in learner._related().values()), width)
                self.assertIn("copy(x0)", learner.active())
                child = next(r for r in learner.library.macro_rules()
                             if r.metadata["expression"] == "copy(x0)")
                self.assertTrue(any(s.rule_id == child.rule_id for r in learner.library.macro_rules()
                                    if r.status == "active" for s in r.steps))
                sample = (5., .91, 0.)
                self.assertAlmostEqual(learner.predict(sample, 0.), target(*sample))

    def test_association_pruning_cannot_lower_active_screen(self):
        learner = self.learn_with_associations(2, lambda x, y, z: x + .01*z)
        self.assertEqual(learner.active(), ["copy(x0)"])
        self.assertFalse(any(e["action"] == "propose" and e["step"] > 24 for e in learner.events))

    def test_bad_unselected_arm_cannot_leave_partial_credit(self):
        for bad in (float("inf"), float("nan"), 1e200):
            with self.subTest(bad=bad):
                learner = ResidualRuleSearch(context_selection=True)
                expr = ("select", ("le", "x0", 1.), "x0", "x1")
                rule = learner._compile(expr)
                learner.expressions[rule.rule_id] = expr
                learner.predict((0., 1e200), .5, learn=True)
                if bad != 1e200:
                    learner.loss = lambda value, actual: bad if value == 1e200 else (value - actual)**2
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    learner.settle(1.)
                self.assertEqual((learner.clock, learner.feedback_count), (0, 0))
                self.assertEqual(learner.library.evidence_for(rule.rule_id).tries, 0)
                self.assertFalse(learner.history or learner.session.kernel.feedback or learner.branch_gains)
                self.assertFalse(learner.increment or learner.recent)
                self.assertIsNotNone(learner.pending)
                learner.loss = lambda value, actual: float(value != actual)
                learner.settle(1.)
                self.assertEqual((learner.clock, learner.feedback_count), (1, 1))

    def test_overflowing_proposal_does_not_drop_valid_fact(self):
        learner = ResidualRuleSearch(window=1, interval=1)
        learner.predict((1e200,), 0., learn=True)
        self.assertEqual(learner.settle(1.), 1.)
        self.assertEqual(learner.clock, 1)
        self.assertFalse(learner.pending)

    def test_discovery_is_not_validation(self):
        learner = ResidualRuleSearch(window=8, interval=8, confirmations=3)
        stream = association(7)
        for i in range(24):
            inputs, baseline, tree, observed = next(stream)
            self.assertEqual(learner.predict(inputs, baseline, memory=tree, learn=True), baseline)
            learner.settle(observed)
            if i == 7:
                self.assertFalse(learner.active())
                self.assertTrue(learner.expressions)
                self.assertFalse(any(e.tries for e in learner.library.evidence.values()))
        self.assertEqual(learner.active(), ["read(read(x0))"])
        inputs, baseline, tree, observed = next(stream)
        old = (learner.clock, len(learner.session.kernel.episodes), learner.feedback_count)
        self.assertEqual(learner.predict(inputs, baseline, memory=tree), observed)
        self.assertEqual(learner.predict(inputs, baseline), baseline)
        self.assertEqual(old, (learner.clock, len(learner.session.kernel.episodes),
                               learner.feedback_count))

    def test_graph_relay_guides_a_limited_frontier_without_credit(self):
        bank = EdgeBank()
        bank.observe_association(90, 91)
        bank.observe_association(91, 12)
        learner = ResidualRuleSearch(window=8, interval=8, confirmations=3, width=1)
        learner.bind_associations(bank, (10, 11, 12), 90)
        for i in range(24):
            # x0 is closer to the label than x2, but is unreliable. Only
            # the graph connects x2 to the target under a width-one budget.
            learner.predict((str(i+2) if i % 3 else str(i), str(i+1),
                             str(i+2) if i % 2 else str(i)), "?", learn=True)
            learner.settle(str(i+2))
            if i == 7:
                self.assertFalse(learner.active())
                self.assertGreater(learner._related()["x2"], 0)
        self.assertEqual(learner.active(), ["copy(x2)"])
        self.assertEqual(learner.predict(("q", "r", "s"), "?"), "s")

    def test_backward_relay_across_distinct_memory_records(self):
        learner = ResidualRuleSearch(window=8, interval=8, confirmations=3)
        for i in range(24):
            a, b, c, d, e = (f"{i}-{j}" for j in range(5))
            tree = tree_of([(b, c), (d, e), (a, b), (c, d)])
            learner.predict([a], b, memory=tree, learn=True)
            learner.settle(e)
        self.assertEqual(learner.active(), ["read(read(read(read(x0))))"])

    def test_invalid_lifecycle_and_no_error(self):
        learner = ResidualRuleSearch()
        for _ in range(64):
            learner.predict((1., 2.), 1., learn=True)
            with self.assertRaises(RuntimeError):
                learner.predict((3., 4.), 3., learn=True)
            learner.settle(1.)
            with self.assertRaises(RuntimeError):
                learner.settle(1.)
        self.assertFalse(learner.expressions)

    def test_new_identifiers_and_logic(self):
        for make in (association, logic):
            learner, row = score(make(7), make(107), 128, 128)
            self.assertGreater(row["baseline"], 0.)
            self.assertEqual(row["learned"], 0.)
            self.assertTrue(learner.active())
            self.assertGreater(learner.feedback_count, 0)

    def test_change_retires_rule_and_releases_capacity(self):
        learner = ResidualRuleSearch(window=8, interval=8, capacity=1, confirmations=2)
        for i, (x, base, memory, actual) in zip(range(32), association(7)):
            learner.predict(x, base, memory=memory, learn=True)
            learner.settle(actual if i < 24 else base)
        self.assertFalse(learner.active())
        self.assertFalse(learner.library.macro_rules())
        self.assertIn("retired", {e["action"] for e in learner.events})

    def test_learned_macro_is_reused(self):
        learner, row = score(trajectory(7), trajectory(107), 192, 100)
        self.assertLess(row["learned"], row["baseline"])
        rules = [r for r in learner.library.macro_rules() if r.status == "active"]
        self.assertTrue(any(s.rule_id.startswith("learned_") for r in rules for s in r.steps))

    def test_retiring_standalone_rule_preserves_verified_parent(self):
        learner, _ = score(trajectory(7), trajectory(107), 192, 100)
        parent = next(r for r in learner.library.macro_rules()
                      if r.status == "active" and any(s.rule_id.startswith("learned_")
                                                     for s in r.steps))
        step = next(s for s in parent.steps if s.rule_id.startswith("learned_"))
        child = learner.library.retire(step.rule_id, step.version)
        self.assertFalse(learner.library.discard_retired(child))
        self.assertNotEqual(learner.predict((1., .9, 1.), 1.), 1.)

    def test_unrelated_outcomes(self):
        learner, _ = score(logic(7, noise=True), logic(107, noise=True), 128, 128)
        self.assertFalse(learner.active())
