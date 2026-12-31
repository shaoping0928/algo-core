import pickle
import unittest

from core.arch import InternalAction, NodeDecisionPolicy, PairedOutcome


class NodeDecisionTests(unittest.TestCase):
    def test_empirical_bounds_only_apply_at_prediction_and_follow_the_window(self):
        policy = NodeDecisionPolicy(("cost",), ("revise",), capacity=2, limit_to_support=True)

        def query(x):
            return policy.choose([InternalAction("revise", (), (x,))])

        for x, gain in ((1., -1.), (1.001, 1.)):
            policy = policy.updated(PairedOutcome(query(x), 0., gain))
        far = query(20.)
        self.assertEqual(far.expected, query(1.001).expected)
        self.assertEqual(far.action.readings, (20.,))
        policy = policy.updated(PairedOutcome(far, 0., -1.))
        self.assertEqual(query(-5.).expected, query(1.001).expected)
        self.assertLess(query(20.).expected, 0.)
        self.assertGreater(query(1.001).expected, 0.)

    def test_an_untried_operation_cannot_take_credit_from_another_operation(self):
        policy = NodeDecisionPolicy(("load",), ("write", "wait"))
        write = InternalAction("write", (1,), (.5,))
        wait = InternalAction("wait", (1,), (.5,))
        learned = policy.updated(PairedOutcome(policy.choose([write]), 0, 4))
        self.assertTrue(learned.choose([write]).preferred)
        self.assertEqual(learned.choose([wait]).expected, 0)
        self.assertFalse(learned.choose([wait]).preferred)
        self.assertEqual(learned.choose([wait, write]).action.kind, "write")

    def test_retrieval_and_recomputation_depend_on_visible_evidence(self):
        # Paired measurements on a shared future. Each operation helps in
        # one context and hurts in the other, with identical overall gains.
        policy = NodeDecisionPolicy(("available", "missing"), ("retrieve", "recompute"))
        for i in range(16):
            readings = (.8, .2) if i % 2 == 0 else (.2, .8)
            kind = "retrieve" if i % 4 < 2 else "recompute"
            action = InternalAction(kind, (i,), readings)
            shadow = policy.choose([action], exploration=1.)
            self.assertTrue(shadow.exploring)
            outcome = (3, 1, 1, 3)[i % 4]
            policy = policy.updated(PairedOutcome(shadow, baseline=2, alternative=outcome))

        frozen = pickle.dumps(policy)
        for readings, wanted in (((.75, .25), "retrieve"), ((.25, .75), "recompute")):
            with self.subTest(readings=readings):
                options = [InternalAction(kind, (object(),), readings) for kind in policy.kinds]
                for order in (options, options[::-1]):
                    best = policy.choose(order)
                    self.assertFalse(best.exploring)
                    self.assertTrue(best.preferred)
                    self.assertEqual(best.action.kind, wanted)
                for action in options:
                    only = policy.choose([action])
                    self.assertEqual(only.preferred, action.kind == wanted)
                    if only.preferred:
                        self.assertGreater(only.expected, 0)
                    else:
                        self.assertLess(only.expected, 0)
                    # Relabel the object without changing the node readings.
                    renamed = InternalAction(action.kind, (10**12,), readings)
                    swapped = policy.choose([renamed])
                    self.assertIs(swapped.action, renamed)
                    self.assertEqual(swapped.expected, only.expected)
        self.assertEqual(pickle.dumps(policy), frozen)

    def test_cold_shadow_and_bounded_lazy_comparison(self):
        policy = NodeDecisionPolicy(("spread",), ("refine",))
        self.assertIsNone(policy.choose([]))

        def actions():
            yield InternalAction("refine", ("a",), (.1,))
            yield InternalAction("refine", ("b",), (.9,))
            self.fail("read past the comparison limit")

        shadow = policy.choose(actions(), limit=2)
        self.assertTrue(shadow.exploring)
        self.assertFalse(shadow.preferred)
        self.assertEqual(shadow.evaluated, 2)
        self.assertEqual(policy.choose(actions(), limit=2), shadow)
        self.assertEqual((policy.count, policy.history), (0, ()))
        trained = policy.updated(PairedOutcome(shadow, baseline=7, alternative=7))
        self.assertFalse(trained.choose(actions(), limit=2).preferred)

    def test_delayed_feedback_is_versioned_and_history_is_bounded(self):
        policy = NodeDecisionPolicy(("age",), ("refresh",), capacity=2)
        values = [1.]
        selected = policy.choose([InternalAction("refresh", (5,), values)])
        values[0] = 99.
        policy.choose([InternalAction("refresh", (6,), values)])
        feedback = PairedOutcome(selected, baseline=-3, alternative=-1)
        self.assertEqual(feedback.gain, 2)
        current = policy.updated(feedback)
        self.assertEqual(policy.history, ())
        self.assertEqual(current.history[0].choice.action.readings, (1.,))
        for age in (2., 3.):
            before = pickle.dumps(current)
            choice = current.choose([InternalAction("refresh", (7,), (age,))])
            later = current.updated(PairedOutcome(choice, baseline=1, alternative=0))
            self.assertEqual(pickle.dumps(current), before)
            current = later
        self.assertEqual(current.count, 3)
        self.assertEqual([r.choice.revision for r in current.history], [1, 2])
        restored = pickle.loads(pickle.dumps(current))
        for stale in (feedback, current.history[-1]):
            with self.assertRaises(ValueError):
                restored.updated(stale)

    def test_invalid_layout_budget_observations_and_feedback(self):
        for names, kinds in (((), ("read",)), (("x",), ()), (("x", "x"), ("read",)),
                             (("action.read",), ("read",)), (("x",), ("read", "read"))):
            with self.subTest(names=names, kinds=kinds), self.assertRaises(ValueError):
                NodeDecisionPolicy(names, kinds)
        for args in (dict(capacity=0), dict(capacity=True), dict(seed=-1), dict(seed=2**32)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                NodeDecisionPolicy(("x",), ("read",), **args)
        policy = NodeDecisionPolicy(("x",), ("read",))
        for args in (dict(limit=0), dict(limit=True), dict(exploration=-.1),
                     dict(exploration=1.1), dict(exploration=float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                policy.choose([], **args)
        for data in (("", (), (1,)), ("read", [], (1,)), ("read", (), (float("inf"),)),
                     ("write", (), (1,)), ("read", (), (1, 2))):
            with self.subTest(data=data), self.assertRaises(ValueError):
                policy.choose([InternalAction(*data)])
        choice = policy.choose([InternalAction("read", (), (1,))])
        different = NodeDecisionPolicy(("y",), ("read",))
        with self.assertRaisesRegex(ValueError, "layout"):
            different.updated(PairedOutcome(choice, baseline=0, alternative=1))
        for ref, alt in ((float("nan"), 0.), (0., float("inf")), (-1e308, 1e308)):
            with self.subTest(ref=ref, alt=alt), self.assertRaises(ValueError):
                policy.updated(PairedOutcome(choice, baseline=ref, alternative=alt))
        self.assertEqual(policy.count, 0)
