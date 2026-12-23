"""Real continuations, delayed feedback and host boundaries."""
import operator
import pickle
import unittest
from unittest.mock import Mock

from core.arch import DemandPredictor, OutcomeQuery, SequentialDecisionPolicy


def _read_request(policy, *, learn=False, handle=7):
    visible = []

    def observe():
        return ((1,), {}) if visible else ((0,), {"read": (handle,)})

    def execute(action):
        visible.append(action.objects)
        return (42,)

    return policy.run(observe, execute, budget=2, learn=learn)


class SequentialDecisionTests(unittest.TestCase):
    def test_node_transitions_and_single_credit_with_fresh_objects(self):
        p = SequentialDecisionPolicy(["visible"], ["read"], cost=.2)
        trace = _read_request(p, learn=True)
        self.assertEqual([s.action.kind for s in trace.steps], ["read", "stop"])
        self.assertEqual(trace.steps[-1].reason, "exhausted")
        self.assertEqual(trace.steps[0].result, (42,))
        first, last = p.settle(trace, 1.)
        self.assertEqual((first.episode, first.step, last.step), (0, 0, 1))
        self.assertEqual(first.state.vector.tolist(), [0., 2., 1.])
        self.assertEqual(first.next_state.vector.tolist(), [1., 1., 0.])
        self.assertIs(first.next_state, last.state)
        self.assertEqual(first.state.node_ids.tolist(), [0, 1, 2])
        self.assertEqual((first.signal.dopamine, first.signal.done), (-.2, False))
        self.assertEqual((last.signal.dopamine, last.signal.done), (1., True))
        self.assertEqual([p.actions[r.action] for r in (first, last)], ["read", "stop"])
        before = pickle.dumps(p)
        first.state.vector[0] = 999
        frozen = _read_request(p, handle=101)
        self.assertEqual(frozen.steps[0].action.objects, (101,))
        self.assertAlmostEqual(frozen.steps[0].options[1].value, .8)
        self.assertEqual(pickle.dumps(p), before)

    def test_cancel_reject_foreign_stale_and_invalid_feedback_without_updates(self):
        p = SequentialDecisionPolicy(["visible"], ["read"])
        before = pickle.dumps(p)
        trace = _read_request(p, learn=True)
        pending = pickle.dumps(p)
        with self.assertRaises(RuntimeError):
            _read_request(p, learn=True)
        frozen = _read_request(p)
        for wrong in (frozen, pickle.loads(pickle.dumps(trace))):
            with self.assertRaises(ValueError):
                p.settle(wrong, 1)
        with self.assertRaises(ValueError):
            p.settle(trace, float("nan"))
        self.assertEqual(pickle.dumps(p), pending)
        p.cancel(trace)
        self.assertEqual(pickle.dumps(p), before)
        new = _read_request(p, learn=True)
        with self.assertRaises(ValueError):
            p.settle(trace, 1)
        p.settle(new, 1)
        with self.assertRaises(ValueError):
            p.settle(new, 1)
        self.assertEqual(p.count, 1)

    def test_legal_mask_changes_and_failed_execution_cannot_train(self):
        p = SequentialDecisionPolicy(["x"], ["read", "apply"])
        fail = Mock(side_effect=LookupError)
        with self.assertRaises(LookupError):
            p.run(lambda: ((0,), {"read": ()}), fail, budget=2, learn=True)
        self.assertIsNone(p.pending)
        self.assertEqual(p.count, 0)
        _trace = _read_request(p, learn=True)
        p.settle(_trace, 1)
        for budget, legal, reason in ((2, {"apply": ()}, "unseen"), (2, {}, "exhausted"),
                                      (0, {"read": ()}, "budget")):
            trace = p.run(lambda: ((0,), legal), fail, budget=budget)
            self.assertEqual((len(trace.steps), trace.steps[0].reason, trace.cost), (1, reason, 0))
        fail.assert_called_once()
        for bad in [((float("inf"),), {}), ((), {}), ((0,), {"stop": ()}),
                    ((0,), {"apply": []}), ((0,), {"unknown": ()})]:
            with self.assertRaises(ValueError):
                p.run(lambda: bad, fail, budget=1, learn=True)
        self.assertIsNone(p.pending)

    def test_equal_terminal_readings_keep_credit_of_different_final_operations(self):
        # Neither action changes the observed vector. They have opposite
        # terminal effects. Reusing the aggregate terminal mean loses this.
        p = SequentialDecisionPolicy(["x"], ["a", "b"], cost=.1, exploration=.5)
        observe = lambda: ((0,), {"b": (), "a": ()})
        for _ in range(60):
            trace = p.run(observe, lambda _: (), budget=1, learn=True)
            kind = trace.steps[0].action.kind
            p.settle(trace, {"stop": 0., "a": -1., "b": 1.}[kind])
        read, stop = p.run(observe, lambda _: (), budget=1).steps
        self.assertEqual((read.action.kind, stop.reason), ("b", "budget"))
        self.assertEqual({o.kind: o.value for o in read.options}, {"stop": 0., "a": -1.1, "b": .9})

    def test_can_stop_before_spending_and_revise_a_previously_useful_action(self):
        p = SequentialDecisionPolicy(["visible"], ["read"], cost=.2, exploration=.5, window=8)
        for reward, choice in ((1., "read"), (0., "stop")):
            for _ in range(100):
                t = _read_request(p, learn=True)
                p.settle(t, reward if len(t.steps) > 1 else .2)
            step = _read_request(p).steps[0]
            self.assertEqual((step.action.kind, step.reason), (choice, "greedy"))
            self.assertTrue(all(o.support > 0 for o in step.options))

    def test_capacity_budget_and_window_bound_even_repeated_operations(self):
        p = SequentialDecisionPolicy(["x"], ["repeat"], capacity=2, window=3, exploration=1.)
        for i in range(100):
            trace = p.run(lambda: ((i % 2,), {"repeat": ()}), lambda _: (), budget=3, learn=True)
            self.assertLessEqual(len(trace.steps), 4)
            p.settle(trace, 1.)
        self.assertLessEqual(len(p._values), 2)
        self.assertTrue(all(len(v.samples) <= 3 for row in p._values.values() for v in row.values()))


class SequentialDemandTests(unittest.TestCase):
    def test_learning_can_reopen_consensus_and_settle_only_actual_calls(self):
        p = DemandPredictor([OutcomeQuery("either", ("a", "b"), operator.or_)],
                            sequential_cost=.05, exploration=.5)
        raw = {"a": {"r": False}, "b": {"r": False}}
        refined = {"a": {"s": False}, "b": {"s": True}}
        for _ in range(100):
            p.predict(raw, refine=refined, budget=1, learn=True)
            p.settle(dict(a=False, b=True))
        a, b = Mock(side_effect=AssertionError), Mock(return_value=refined["b"])
        before = pickle.dumps(p)
        report = p.predict(raw, refine=dict(a=a, b=b), budget=1)
        self.assertEqual(report.refined, ("b",))
        self.assertEqual(report.answers, {"either": True})
        self.assertEqual([o.value for o in report.trace.steps[0].options], [-1., -1.05, .95])
        b.assert_called_once()
        a.assert_not_called()
        self.assertEqual(pickle.dumps(p), before)

    def test_pending_is_bound_to_factual_issue_across_bad_feedback_and_frozen_reads(self):
        p = DemandPredictor([OutcomeQuery("yes", ("x",), bool)], sequential_cost=.1)
        raw = dict(x={0: 0, 1: 1})
        fine = dict(x={"s": 1})
        report = p.predict(raw, refine=fine, context=(1,), learn=True)
        report.answers.clear()
        before = pickle.dumps(p)
        p.predict(raw, refine=fine, budget=0)
        for obs, value in (({}, 1.), ({"x": 0}, float("inf"))):
            with self.assertRaises(ValueError):
                p.settle(obs, utility=value)
            self.assertEqual(pickle.dumps(p), before)
        p = pickle.loads(before)
        fb = p.settle({"x": 1}, utility=.75)
        self.assertEqual(fb.correct, {"yes": True})
        self.assertEqual([r.signal.dopamine for r in fb.transitions], [-.1, .75])
        self.assertEqual(set(fb.errors), {("coarse", "x", 0), ("coarse", "x", 1), ("fine", "x", "s")})
        before = pickle.dumps(p)
        p.predict(raw, refine=fine, learn=True)
        p.cancel()
        self.assertEqual(pickle.dumps(p), before)
