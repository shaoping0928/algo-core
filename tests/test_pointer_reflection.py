import pickle
import unittest
from unittest.mock import patch

from core.arch import DiscoveryConfig, EdgeBank, InternalControlConfig
from core.arch.internal_ledger import InternalLedger
from tests.test_pointer_search import controller, load, teach


def model(**options):
    return controller(max_hops=1, evaluation="incremental", discovery=DiscoveryConfig(
        control=InternalControlConfig(**options)))


class ReflectionTests(unittest.TestCase):
    def test_previous_loss_is_a_reading_and_not_counterfactual_credit(self):
        from probes.pointer_reflection import run

        a = run("returning", True, steps=9)["events"]
        b = run("constant_target", True, steps=9)["events"]
        self.assertEqual(a[6]["forecast"], b[6]["forecast"])
        self.assertTrue(a[6]["skipped"] and b[6]["skipped"])
        self.assertEqual([s[6]["fact"]["loss"] for s in (a, b)], [1, 0])
        self.assertEqual([s[6]["forecast"][0]["gain"] for s in (a, b)], [0, 0])
        self.assertEqual([s[7]["forecast"][0]["action"] for s in (a, b)],
                         ["recall", "stop"])
        self.assertTrue(a[8]["correct"])

    def test_in_flight_legacy_checkpoint(self):
        m = model()
        load(m, ("k", 9))
        m.forecast(["k"], baseline=1, learn=True)
        plan = m.rules.pending[0].plan
        del plan.review_start
        for flag in ("observe_facts", "reflection"):
            vars(plan.config).pop(flag)
        m = pickle.loads(pickle.dumps(m))
        m.observe_result(["k"], 9)
        policy = m.rules.internal_control
        self.assertIsNone(policy.last_fact)
        self.assertEqual([e.action for e in policy.last], ["recall", "search"])

    def test_observation_is_inert_and_records_only_issued_reads(self):
        base, observed = model(), model(observe_facts=True)
        for i in range(12):
            for m in (base, observed):
                load(m, (i, "key", i+40))
                m.forecast([i], baseline=-1, learn=True)
            a, b = base.rules, observed.rules
            snap, _, result, trials = b.pending
            self.assertEqual(a.pending[2:], (result, trials))
            self.assertEqual({t.path: t.value for t in snap.issued_trials}, trials)
            for m in (base, observed):
                m.observe_result([i], i+40)
            self.assertEqual(a.evidence, b.evidence)
            u, v = a.internal_control, b.internal_control
            self.assertEqual((u.last, u.credits, u.effects), (v.last, v.credits, v.effects))
            self.assertIsNone(u.last_fact)
            self.assertEqual(v.last_fact.trials, len(trials))
            self.assertEqual(v.last_fact.forecast_events, len(snap.plan.events))
            self.assertEqual(sum(op.gain for op in v.last + v.credits),
                             v.last_fact.baseline_loss - v.last_fact.loss)
        first, second = b.discovery_state.history[:2]
        self.assertFalse(first.view.issued_trials)
        trial, = second.view.issued_trials
        self.assertEqual(second.view.fact_step, 2)
        self.assertFalse(second.view.known)
        self.assertEqual(second.view.records[trial.trace[-1].record], (1, "key", 41))
        self.assertEqual((trial.value, trial.trace[-1].target), (41, 2))
        frozen = pickle.dumps(b)
        observed.forecast([11], baseline=-1)
        self.assertEqual(frozen, pickle.dumps(b))

    def test_skipped_outcomes_recorded_once_and_never_open_tree(self):
        for params, reason in ((dict(cost=1.), "yield"), (dict(budget=0), "budget")):
            m = model(reflection=True, log_capacity=2, **params)
            for actual in (9, 1, 9):
                load(m, ("k", 9))
                with patch.object(m.tree, "focused_record", side_effect=AssertionError):
                    teach(m, ["k"], actual, 1)
                policy = m.rules.internal_control
                fact = policy.last_fact
                self.assertEqual((fact.skipped, fact.loss, fact.trials, fact.stop_reason),
                                 (True, int(actual != 1), 0, reason))
                self.assertEqual(len(policy.last), 1)
                self.assertFalse(policy.credits)
                self.assertFalse(policy.effects)
                self.assertFalse(m.rules.discovery_state.history)
                self.assertEqual(policy.ledger.kernel.feedback[-1].metadata["loss"], fact.loss)
                self.assertEqual(policy.ledger.kernel.feedback[-1].gain, 0)
            self.assertEqual([f.step for f in policy.ledger.facts], [2, 3])

    def test_review_can_resume_after_yield_but_cannot_reset_budget(self):
        for budget, expected in ((1, ["recall", "stop"]), (2, ["recall", "stop", "search"])):
            m = model(reflection=True, budget=budget)
            m.rules.bind_discovery_associations(EdgeBank(), {"k": 0})
            load(m, ("k", 9))
            original = m.rules.internal_control.estimate
            def estimate(kind, *args):
                return (0., -1.) if kind == "associate" else original(kind, *args)
            with patch.object(m.rules.internal_control, "estimate", side_effect=estimate):
                paths = teach(m, ["k"], 9, 1)
            policy = m.rules.internal_control
            self.assertEqual([e.action for e in policy.last], expected)
            self.assertEqual(policy.last_fact.forecast_events, 2)
            self.assertEqual(sum("loss" in f.metadata for f in policy.ledger.kernel.feedback), 1)
            if budget == 2:
                path, = paths
                self.assertEqual(m.rules.evidence[path].hits, 0)
                self.assertEqual([s.index for s in policy.sources[path]], [0, 2])
                self.assertEqual(policy.ledger.kernel.feedback[-1].metadata["phase"], "review")
            else:
                self.assertFalse(paths)

    def test_rejected_settlement_cancel_and_freeze_are_inert(self):
        m = model(reflection=True)
        load(m, ("k", 9))
        m.forecast(["k"], learn=True)
        load(m, ("k", 9))
        self.assertFalse(m.rules.internal_control.last_fact)
        m.forecast(["k"], learn=True)
        before = pickle.dumps((m.rules.internal_control, m.rules.pending[0].plan))
        with patch.object(InternalLedger, "append", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                m.observe_result(["k"], 9)
        self.assertEqual(before, pickle.dumps((m.rules.internal_control, m.rules.pending[0].plan)))
        m.observe_result(["k"], 9)
        with self.assertRaises(RuntimeError):
            m.observe_result(["k"], 9)
        self.assertEqual(len(m.rules.internal_control.ledger.facts), 1)
        self.assertEqual(len(m.rules.discovery_state.history), 1)

    def test_invalid_flags(self):
        for flag in ("reflection", "observe_facts"):
            with self.assertRaises(ValueError):
                InternalControlConfig(**{flag: 1})
