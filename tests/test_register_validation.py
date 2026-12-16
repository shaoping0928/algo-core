import pickle
from copy import deepcopy
import unittest
from dataclasses import replace
from types import SimpleNamespace

from core.arch import RegisterConfig
from core.arch.decision_registers import DecisionRegisters
from core.arch.register_validation import AccumulationReport, _compare, validate_accumulation
from tests.test_decision_registers import build, state


def config():
    return RegisterConfig(second="adaptive", feedback="history", reinterpret=True,
                          explore_pairs=True, accumulate=True, validate_accumulation=True)


class _View:
    """Supply anonymous committed reads to isolate the error estimator."""

    def __init__(self, index):
        self.index = index

    def episode(self, ep):
        return self

    def decide(self, x):
        return None, SimpleNamespace(query=(), read=x[self.index], second_read=())


class ValidationTests(unittest.TestCase):
    def test_rolling_deploys_the_scored_snapshot_only_once(self):
        with self.assertRaises(ValueError):
            RegisterConfig(rolling_validation=True)
        m = build(replace(config(), rolling_validation=True))
        reg = m.value.state_map
        batch = m.collect_round(120)
        encoded = m.fit(batch)
        first = reg.active_policy
        pending = reg.pending_policy
        self.assertIsNotNone(first)
        self.assertIs(reg.episode(1).model, first)
        self.assertIsNot(first.delayed, reg.delayed)
        self.assertLess(reg.accumulation_report.trained_through, pending.through)
        self.assertEqual(reg.accumulation_report.tested_through, pending.through)
        # Reviewing the same facts or a view with replay duplicates cannot
        # make the full fit eligible.
        reg.review(m._register_evidence, encoded[::-1] + encoded)
        self.assertIs(reg.pending_policy, pending)
        self.assertIs(reg.active_policy, first)
        before = pickle.dumps(pending)
        new = m.collect_round(60)
        self.assertEqual(before, pickle.dumps(pending))
        encoded = m.fit(batch + new)
        later = reg.accumulation_report
        self.assertEqual(later.changes.steps, len(new))
        self.assertLessEqual(later.changes.reads_changed, later.changes.steps)
        self.assertEqual(later.trained_through, pending.through)
        self.assertEqual(later.test_episodes, len({r.episode for r in new if r.signal.done}))
        self.assertIs(reg.active_policy.delayed, pending.policy.delayed)
        self.assertIsNot(reg.active_policy.delayed, reg.delayed)
        self.assertIsNone(reg.pending_policy.policy.active_policy)
        self.assertIsNone(reg.pending_policy.policy.pending_policy)
        self.assertIs(reg.episode(1, seed=5).model, reg.active_policy)
        snapshot = pickle.dumps(reg)
        view = reg.reinterpret(encoded)
        self.assertTrue(all(row.state.info["register_view"].version == reg.active_policy.version
                            for row in view))
        m.evaluate(4)
        self.assertEqual(snapshot, pickle.dumps(reg))
        m.reset_run_state()
        self.assertIsNone(reg.pending_policy)
        self.assertIsNone(reg.active_policy)
        self.assertIsNone(reg.accumulation_report)

    def test_single_episode_updates_match_combined_validation(self):
        m = build(replace(config(), rolling_validation=True))
        m.fit(m.collect_round(120))
        reg = m.value.state_map
        combined = deepcopy(reg)
        episodes = m.encode_transitions(m.collect_round(24))
        start = episodes[0].episode
        first = [r for r in episodes if r.episode == start]
        later = [r for r in episodes if r.episode > start]
        value = m._register_evidence
        combined.review(value, episodes)
        old = reg.active_policy
        reg.review(value, first)
        self.assertIs(reg.active_policy, old)
        saved = pickle.dumps(reg.pending_policy)
        reg.review(value, first)
        self.assertEqual(saved, pickle.dumps(reg.pending_policy))
        reg.review(value, later)
        self.assertIsNot(reg.active_policy, old)
        self.assertEqual(reg.accumulation_report, combined.accumulation_report)

    def test_opt_in_and_exploration(self):
        for field in ("accumulate", "reinterpret"):
            with self.assertRaises(ValueError):
                replace(config(), **{field: False})
        reg = DecisionRegisters(config(), [(0, 0)])

        def writes(seed=None):
            s = reg.episode(0, seed=seed)
            return [s.decide(state(x))[1].derived for x in (1., 2., 3.)]

        self.assertFalse(any(writes()))
        exploratory = [writes(i) for i in range(20)]
        self.assertTrue(any(map(any, exploratory)))
        reg.accumulation_report = AccumulationReport(accepted=True)
        self.assertTrue(any(writes()))
        self.assertEqual(exploratory, [writes(i) for i in range(20)])

    def test_prequential_support_and_same_action(self):
        def row(i, action, x):
            return SimpleNamespace(episode=i, state=((1,), (x,)), signal=x, action=action)

        raw, merged = _View(0), _View(1)
        # Even a second occurrence cannot use feedback from the same episode.
        blocks = [[row(i, i, 1), row(i, i, 0)] for i in range(12)]
        result = _compare(raw, merged, blocks, float, 0)
        self.assertEqual(result.compared, 0)
        self.assertFalse(result.accepted)
        for block in blocks:
            for r in block:
                r.action = 0
        result = _compare(raw, merged, blocks, float, 0)
        self.assertEqual(result.compared, 22)
        self.assertTrue(result.accepted)
        self.assertLess(result.merged_error, result.raw_error)
        self.assertFalse(_compare(merged, raw, blocks, float, 0).accepted)
        self.assertFalse(_compare(merged, merged, blocks, float, 0).accepted)

    def test_replay_isolation_and_frozen_evaluation(self):
        m = build(config())
        rows = m.fit(m.collect_round(120))
        reg = m.value.state_map
        report = reg.accumulation_report
        self.assertGreater(report.fit_episodes, 0)
        self.assertGreater(report.compared, 0)
        snapshot = pickle.dumps(reg)
        factual = pickle.dumps(m._register_evidence)
        replay = validate_accumulation(reg, m._register_evidence, rows[::-1] + rows)
        self.assertEqual(report, replay)
        self.assertEqual(factual, pickle.dumps(m._register_evidence))
        self.assertFalse(validate_accumulation(reg, m._register_evidence, rows[:1]).accepted)
        with self.assertRaises(ValueError):
            validate_accumulation(reg, m._register_evidence, reg.reinterpret(rows))
        events = []
        m.evaluate(5, register_trace=events.append)
        self.assertTrue(all(e.operations <= 2 and len(e.retained) <= 2 for e in events))
        self.assertEqual(snapshot, pickle.dumps(reg))
