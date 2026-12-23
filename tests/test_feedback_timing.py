"""Issued votes, delayed labels and independent continuations."""
from dataclasses import replace
from itertools import islice
import pickle
import unittest
from unittest.mock import patch

from core.arch import EvaluationConfig, FeedbackTiming, RetentionConfig
from probes.internal_state_transition_probe import build_host, warm_source
from probes.pointer_retention_probe import _issue, controller, stream


def issue(model, gains, reading=0):
    ticket = model.start()
    for age, gain in zip(model.config.ages, gains):
        ticket = model.observe(ticket, age, gain, (reading,))
    return ticket


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.model = FeedbackTiming(("state",), EvaluationConfig(ages=(1, 2, 3), followup=1),
                                    horizon=2, window=4, capacity=16)

    def test_same_prefix_cannot_use_the_future_to_choose(self):
        model = self.model
        ticket = issue(model, (1, 0, 1))
        before = pickle.dumps(model)
        positive, a = model.updated(ticket, elapsed=4, cumulative_gain=2)
        negative, b = model.updated(ticket, elapsed=4, cumulative_gain=0)
        self.assertEqual(before, pickle.dumps(model))
        for report in (a, b):
            self.assertEqual((report["selected"], report["credit"]), (2, 0))
        self.assertEqual(positive.policies[2].history[-1][-1], -1)
        self.assertEqual(negative.policies[2].history[-1][-1], 1)
        # Continuing at age 1 would have stopped at age 2, even though
        # age 3 would have been better in hindsight on the positive tail.
        self.assertEqual(a["ages"][1]["advantage"], 1)
        tied, _ = model.updated(ticket, elapsed=4, cumulative_gain=1)
        self.assertTrue(all(p.history[-1][-1] == 0 for p in tied.policies.values()))

    def test_learns_to_wait_or_stop_by_context(self):
        model = self.model
        for i in range(12):
            state = i % 2
            ticket = issue(model, (1, 1, -1), state)
            self.assertEqual(ticket.selected, 2)
            model, _ = model.updated(ticket, elapsed=4, cumulative_gain=-2 if state else 0)
        self.assertIsNotNone(model.policies[2].active)
        self.assertEqual(issue(model, (1, 1, -1), 0).selected, 2)
        ticket = issue(model, (1, 1, -1), 1)
        self.assertEqual(ticket.selected, 3)
        _, report = model.updated(ticket, elapsed=4, cumulative_gain=-2)
        self.assertEqual(report["credit"], -2 / 3)

    def test_early_vote_stays_selected_while_later_votes_are_scored(self):
        model = self.model
        for _ in range(12):
            model, _ = model.updated(issue(model, (1, 0, 0)), elapsed=4, cumulative_gain=1)
        t = model.observe(model.start(), 1, 1, (0,))
        self.assertEqual(t.selected, 1)
        t = model.observe(t, 2, 0, (0,))
        t = model.observe(t, 3, -1, (0,))
        trained, r = model.updated(t, elapsed=4, cumulative_gain=-2)
        self.assertEqual((r["selected"], r["credit"]), (1, 2))
        self.assertEqual(trained.policies[2].count, 13)

    def test_configuration_partial_stale_and_inconsistent_tickets(self):
        for ages in ((1,), (1, 1), (3, 2), (0, 1), (True, 2)):
            with self.assertRaises(ValueError):
                EvaluationConfig(ages=ages)
        with self.assertRaises(ValueError):
            RetentionConfig(evaluation=EvaluationConfig())
        with self.assertRaises(ValueError):
            RetentionConfig(improvement="live", horizon=3, evaluation=EvaluationConfig())
        m = self.model
        with self.assertRaises(ValueError):
            m.observe(m.start(), 2, 0, (0,))
        with self.assertRaises(ValueError):
            m.observe(m.start(), 1, float("nan"), (0,))
        t = issue(m, (1, 0, 1))
        for bad, age in ((m.start(), 4), (t, 3), (replace(t, selected=1), 4),
                         (replace(t, observations=(*t.observations[:-1],
                                                   replace(t.observations[-1], gain=0))), 4)):
            with self.assertRaises(ValueError):
                m.updated(bad, elapsed=age, cumulative_gain=1)
        new, _ = m.updated(t, elapsed=4, cumulative_gain=1)
        with self.assertRaises(ValueError):
            new.updated(t, elapsed=4, cumulative_gain=1)


class FeedbackIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = warm_source()

    def make(self, task="parity", *, mode="live", background=True, source=None):
        config = EvaluationConfig(mode=mode, background=background) if mode else None
        return controller(task, "live", source=source or self.source, defer=True,
                          improvement="shadow", evaluation=config)

    def test_detached_pair_matches_locked_pair_while_live_decisions_continue(self):
        background, locked, ordinary = self.make(), self.make(background=False), self.make(mode=None)
        overlap = False
        for i, (rows, ctx, actual) in enumerate(islice(stream("parity", 11506), 29), 1):
            votes = [_issue(m, rows, ctx, learn=True) for m in (background, locked, ordinary)]
            self.assertEqual(votes[0], votes[2])
            for m in (background, locked, ordinary):
                m.observe_result(ctx, actual)
            rt = background.rules.retention
            self.assertEqual(background.rules.evidence, ordinary.rules.evidence)
            self.assertEqual(rt.policy.count, ordinary.rules.retention.policy.count)
            if rt.following and rt.active:
                overlap = True
                self.assertIsNone(rt.active.assessment)
            for h in background.rules.discovery_state.history:
                self.assertFalse(hasattr(h.view, "retention_followup"))
            self.assertEqual(rt.evaluator.count, int(i == 29))
        self.assertTrue(overlap)
        self.assertEqual(rt.last_evaluation, locked.rules.retention.last_evaluation)
        self.assertGreater(rt.policy.count, locked.rules.retention.policy.count)
        self.assertEqual(rt.improver.count, 1)

    def test_background_failure_checkpoint_and_transfer_are_atomic(self):
        m = self.make("binding")
        rules = m.rules
        for i, (rows, ctx, actual) in enumerate(islice(stream("binding", 4014), 26), 1):
            _issue(m, rows, ctx, learn=True)
            if i == 26:
                snapshot = pickle.loads(pickle.dumps(rules))
                a, b = rules.pending[0].retention_followup
                with patch.object(b.internal_control.ledger, "append", side_effect=RuntimeError("abort")):
                    with self.assertRaisesRegex(RuntimeError, "abort"):
                        rules.settle(ctx, actual)
                self.assertIsNotNone(a.pending)
                self.assertIsNotNone(b.pending)
                self.assertEqual(rules.retention.evaluator.count, 0)
                self.assertEqual(rules.retention.improver.count, 0)
                snapshot.settle(ctx, actual)
            rules.settle(ctx, actual)
            if i == 10:
                self.assertEqual(rules.retention.last.gain, -7)
                self.assertEqual(rules.retention.following.elapsed, 8)
                with self.assertRaises(RuntimeError):
                    rules.reuse_retention_policy(self.source)
                rt = self.make("binding", source=rules.retention).rules.retention
                self.assertIsNone(rt.following)
                self.assertEqual(rt.evaluator.count, 0)
        rt = rules.retention
        self.assertEqual(rt.last_evaluation, snapshot.retention.last_evaluation)
        self.assertEqual(rt.evaluator.count, 1)
        self.assertEqual(rt.improver.history[-1][2], -7)
        transferred = self.make("binding", mode="shadow", source=rt).rules.retention
        self.assertEqual(transferred.evaluator.count, 1)
        self.assertEqual(transferred.evaluator.config.mode, "shadow")
        self.assertEqual(rt.evaluator.config.mode, "live")
        self.assertEqual(transferred.improver.count, 0)
        self.assertIsNone(transferred.last_evaluation)

    def test_overlapping_forecasts_share_one_observation_and_cancel_together(self):
        m = self.make()
        for rows, ctx, actual in islice(stream("parity", 11506), 29):
            rt = m.rules.retention
            if rt.following and rt.active and rt.active.shadow:
                seen = set()
                content = m.tree.content

                def once(node):
                    self.assertNotIn(node.id, seen)
                    seen.add(node.id)
                    return iter(content(node))

                with patch.object(m.tree, "content", once):
                    _issue(m, rows, ctx, learn=True)
                view = m.rules.pending[0]
                self.assertTrue(seen)
                for branch in (*view.retention_followup, view.retention_preview):
                    self.assertEqual(branch.pending[0].records, view.records)
                m.begin_episode()
                self.assertIsNone(m.rules.pending)
                self.assertIs(m.rules.retention, rt)
                return
            _issue(m, rows, ctx, learn=True)
            m.observe_result(ctx, actual)
        self.fail("expected two simultaneous pairs")

    def test_selected_credit_only_changes_improver_in_live_mode(self):
        arms = [self.make("binding", mode=mode) for mode in ("live", "shadow")]
        for m in arms:
            timing = m.rules.retention.evaluator
            # Learn to wait beyond eight from anonymous earlier comparisons.
            for _ in range(24):
                t = timing.start()
                for age, gain in zip(timing.config.ages, (0, 0, 0, 1)):
                    t = timing.observe(t, age, gain, (0,) * (len(timing.names) - 1))
                timing, _ = timing.updated(t, elapsed=24, cumulative_gain=2)
            m.rules.retention = replace(m.rules.retention, evaluator=timing)
            for rows, ctx, actual in stream("binding", 11200):
                _issue(m, rows, ctx, learn=True)
                m.observe_result(ctx, actual)
                if m.rules.retention.last_evaluation:
                    break
        live, shadow = (m.rules.retention for m in arms)
        self.assertEqual(live.last_evaluation, shadow.last_evaluation)
        self.assertEqual(live.last_evaluation["selected"], 16)
        self.assertEqual(live.last, shadow.last)
        self.assertEqual(live.improver.history[-1][2], -1)
        self.assertEqual(shadow.improver.history[-1][2], -2)

    def test_host_nodes_and_replay_do_not_pay_for_passive_measurements(self):
        system = build_host(self.source, improvement="live", evaluation=EvaluationConfig())
        model = system.internal_transitions
        count = model.count
        rows = system.collect_round(45)
        samples = system.encode_transitions(rows, observe_regions=False, observe_edges=False)
        pulses = []
        for row, sample in zip(rows, samples, strict=True):
            values = system.node_bank.input_values(sample.next_state)
            prefix = "internal.rule.evaluation."
            nodes = {k[len(prefix):]: v for k, v in values.items() if k.startswith(prefix)}
            if "age" in nodes:
                self.assertEqual(nodes["age"], row.info["internal_next_inputs"][prefix + "age"])
                self.assertEqual("late" in nodes, bool(nodes["closed"]))
                pulses.append(nodes)
        self.assertEqual([p["age"] for p in pulses], [2, 4, 8, 16, 8])
        self.assertEqual(pulses[-1]["closed"], 1.)
        real = sum(row.info.get("internal_decision", {}).get("action", "skip") != "skip"
                   for row in rows)
        self.assertEqual(model.count - count, real)
