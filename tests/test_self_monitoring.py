"""Factual credit, bounded work and portability of an internal policy."""
import pickle
import unittest
from unittest.mock import Mock

from core.arch import SelfMonitor, SequentialDecisionPolicy


class WorkTests(unittest.TestCase):
    def test_mask_overspend_and_price_each_transition_once(self):
        work = {"slow": 4}
        p = SequentialDecisionPolicy(["x"], ["slow"], cost=.05, work=work)
        work["slow"] = 1
        execute = Mock(return_value=())
        observe = lambda: ((0,), {"slow": ()})
        short = p.run(observe, execute, budget=3, learn=True)
        self.assertEqual([o.kind for o in short.steps[0].options], ["stop"])
        self.assertEqual(short.cost, 0.)
        execute.assert_not_called()
        p.cancel(short)
        t = p.run(observe, execute, budget=5, learn=True)
        execute.assert_called_once()
        self.assertEqual([s.remaining for s in t.steps], [5, 1])
        self.assertEqual(t.cost, .2)
        self.assertEqual([r.signal.dopamine for r in p.settle(t, 1.)], [-.2, 1.])
        frozen = p.run(observe, execute, budget=5)
        self.assertAlmostEqual(frozen.steps[0].options[1].value, .8)

    def test_validation_legacy_and_variable_work_probe(self):
        for bad in ([], {"other": 1}, {"stop": 2}, {"x": 0}, {"x": True}, {"x": 1.5}):
            with self.assertRaises(ValueError):
                SequentialDecisionPolicy(["state"], ["x"], work=bad)
        p = SequentialDecisionPolicy(["state"], ["x"], seed=0, exploration=1., work={"x": 4})
        def run():
            return p.run(lambda: ((0,), {"x": ()}), lambda _: (),
                         budget=8, learn=True, sequence_exploration=True)
        # The same drawn target of seven units needs two or seven operations.
        weighted = run()
        self.assertEqual([s.remaining for s in weighted.steps], [8, 4, 0])
        p.cancel(weighted)
        del p._work
        legacy = run()
        self.assertEqual([s.remaining for s in legacy.steps], list(range(8, 0, -1)))


class MonitorTests(unittest.TestCase):
    def test_post_review_truth_updates_the_original_error_only_after_feedback(self):
        m = SelfMonitor(1, seed=0)
        check, review = Mock(return_value=True), Mock(return_value=False)
        report = m.issue(True, (check,), review, learn=True)
        self.assertIs(report.answer, False)
        check.assert_called_once()
        review.assert_called_once()
        self.assertFalse(m.history[0])
        rows = m.settle(report, False)
        self.assertEqual(list(m.history[0]), [(1, True)])
        self.assertEqual([r.signal.dopamine for r in rows], [-.05, -.2, 1.])
        self.assertEqual([s.remaining for s in report.trace.steps], [5, 4, 0])
        self.assertEqual(report.trace.cost, .25)
        self.assertEqual([s.action.kind for s in report.trace.steps], ["check.0", "review", "stop"])
        self.assertIs(rows[0].next_state, rows[1].state)
        self.assertEqual(rows[0].state.vector[:4].tolist(), [0., 0., -1., 0.])
        self.assertEqual(rows[1].state.vector[:4].tolist(), [0., 0., 1., 0.])
        self.assertEqual(rows[2].state.vector[:4].tolist(), [0., 0., 1., 1.])
        self.assertEqual(m.policy.bank.input_values(rows[2].state)["initial.count"], 0.)
        later = m.issue(1, (check,), review, learn=True)
        raw = m.policy.bank.input_values(m.settle(later, True)[0].state)
        self.assertEqual(raw["initial.error"], 1.)
        self.assertEqual(raw["check.0.error.1"], 1.)
        self.assertNotIn("check.0.error.0", raw)
        self.assertTrue(m.initial_errors[-1])  # 1 and True are distinct labels

    def test_no_calls_on_stop_and_no_invention_of_unobserved_pairs(self):
        for seed, history in ((1, True), (5, True), (0, False)):
            m = SelfMonitor(1, seed=seed, use_history=history)
            check, review = Mock(return_value=0), Mock(return_value=False)
            r = m.issue(True, (check,), review, learn=True)
            m.settle(r, False)
            self.assertEqual(check.call_count, int(seed == 0))
            self.assertEqual(review.call_count, int(seed != 1))
            self.assertFalse(m.history[0])
            self.assertEqual(list(m.initial_errors), [True])

    def test_binding_cancellation_and_provider_failure(self):
        m = SelfMonitor(1, seed=0)
        before = pickle.dumps(m)
        with self.assertRaises(ValueError):
            m.issue(1, (lambda: 2,), lambda: 0, learn=True)
        with self.assertRaises(ZeroDivisionError):
            m.issue(1, (lambda: 0,), lambda: 1/0, learn=True)
        self.assertEqual(pickle.dumps(m), before)
        r = m.issue(1, (lambda: 0,), lambda: 0, learn=True)
        pending = pickle.dumps(m)
        other = m.issue(1, (lambda: 0,), lambda: 0)
        for bad in (other, pickle.loads(pickle.dumps(r))):
            with self.assertRaises(ValueError):
                m.settle(bad, 1)
        with self.assertRaises(ValueError):
            m.settle(r, float("nan"))
        with self.assertRaises(RuntimeError):
            m.transfer(seed=5)
        self.assertEqual(pickle.dumps(m), pending)
        m.cancel(r)
        self.assertEqual(pickle.dumps(m), before)
        with self.assertRaises(ValueError):
            m.settle(r, 1)

    def test_transfer_carries_values_only_with_no_fake_local_support(self):
        m = SelfMonitor(1, seed=0, use_initial=False)
        r = m.issue("source-A", (lambda: 1,), lambda: "source-B", learn=True)
        m.settle(r, "source-B")
        before = pickle.dumps(m)
        target = m.transfer(seed=123)
        self.assertNotIn(b"source-", pickle.dumps(target))
        self.assertEqual(target.policy.count, 0)
        self.assertFalse(target.history[0] or target.initial_errors)
        self.assertTrue(all(not v.samples and v.support == 0
                            for row in target.policy._values.values() for v in row.values()))
        def forecast(learn):
            return target.issue("new-A", (lambda: 1,), lambda: "new-B", learn=learn)
        prior = forecast(False)
        self.assertEqual(prior.answer, "new-B")
        self.assertAlmostEqual(prior.trace.steps[0].options[1].value, .75)
        local = forecast(True)
        target.settle(local, "new-A")
        opts = forecast(False).trace.steps[0].options
        self.assertEqual(sum(o.support for o in opts), 1)
        self.assertEqual(pickle.dumps(m), before)

    def test_can_learn_opposite_interpretations_of_a_check(self):
        for flip in (0, 1):
            m = SelfMonitor(1, seed=21, exploration=.4)
            for i in range(700):
                error = i % 2
                r = m.issue("A", (lambda: error ^ flip,), lambda: "B", learn=True)
                m.settle(r, "B" if error else "A")
            before = pickle.dumps(m)
            for error in (0, 1):
                r = m.issue("X", (lambda: error ^ flip,), lambda: "Y")
                self.assertEqual((r.checked, r.reviewed), (0, bool(error)))
                self.assertEqual(r.answer, "Y" if error else "X")
                self.assertEqual(r.trace.steps[0].action.readings[1], 1 - 2*flip)
            self.assertEqual(pickle.dumps(m), before)
