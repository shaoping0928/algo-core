import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from core.arch import RegisterConfig, State, StateTransition, Signal, SystemConfig
from core.arch.decision_registers import DecisionRegisters, RegisterSession
from core.arch.factory import build_reference_q_system
from core.arch.toy import CueDelayWalk


def build(config=RegisterConfig(), **kwargs):
    return build_reference_q_system(
        lambda i: CueDelayWalk(i, delay=5),
        SystemConfig(seed=41, epsilon=1., experience_tree=True, **kwargs),
        registers=config)


def state(*xs):
    return State(xs, node_ids=np.arange(len(xs)), observed_mask=np.ones(len(xs), bool))


class InternalOperationTests(unittest.TestCase):
    def test_pair_is_symmetric_with_explicit_missing_values(self):
        mapping = DecisionRegisters(RegisterConfig(second="adaptive"), [(0, 0), (1, 0)])
        sample = state(1, 1)
        a = ((0, 0, 4.),)
        b = ((1, 0, 5.),)
        sample.info.update(register_read=a, register_second_read=b)
        both = mapping.transform(sample)
        sample.info.update(register_read=b, register_second_read=a)
        np.testing.assert_array_equal(mapping.transform(sample), both)
        sample.info["register_second_read"] = a + ((1, 0, 0.),)
        self.assertFalse(np.array_equal(both, mapping.transform(sample)))
        mapping.config = replace(mapping.config, second="disabled")
        self.assertEqual(mapping.transform(state(1, 1)).shape, both.shape)

    def test_pair_retains_within_record_bindings_and_respects_axis_permutations(self):
        def features(axes, x, y):
            mapping = DecisionRegisters(RegisterConfig(second="adaptive"), axes)
            sample = state(3, 4)
            sample.info.update(register_read=((0, 0, x[0]), (1, 0, x[1])),
                               register_second_read=((0, 0, y[0]), (1, 0, y[1])))
            return mapping.transform(sample)

        axes = [(0, 0), (1, 0)]
        paired = features(axes, (1, 5), (2, 0))
        crossed = features(axes, (1, 0), (2, 5))
        self.assertFalse(np.array_equal(paired, crossed))
        swapped = features(axes[::-1], (1, 5), (2, 0))
        np.testing.assert_array_equal(np.sort(paired), np.sort(swapped))

    def test_second_read_competes_with_write_and_never_evicts_on_read(self):
        mapping = DecisionRegisters(RegisterConfig(second="adaptive"), [(0, 0)])
        a, b, q = [((0, 0, float(x)),) for x in (1, 2, 3)]
        mapping.queries.add(q)
        mapping.relevance[q, a[0]] = .8
        mapping.retention = {a[0]: .1, b[0]: .3, q[0]: .5}
        for score, read in ((.1, False), (.6, True)):
            mapping.second_effects[q, a] = score
            episode = mapping.episode(1)
            episode.decide(state(1))
            episode.decide(state(2))
            active, event = episode.decide(state(3))
            self.assertEqual(event.operations, 2)
            self.assertEqual(event.source, 0)
            self.assertAlmostEqual(event.write_gain, .4)
            self.assertEqual(event.second_source, 1 if read else None)
            self.assertEqual(event.evicted, None if read else 0)
            self.assertEqual(event.written, not read)
            self.assertEqual(active.info["register_second_read"], b if read else ())

    def test_second_read_value_requires_different_evidence_and_action_preferences(self):
        mapping = DecisionRegisters(RegisterConfig(second="adaptive"), [(0, 0)])
        a, b, c, q = [((0, 0, float(x)),) for x in range(4)]
        rows = []
        for i, other in enumerate((b, c)):
            x = state(3)
            x.info.update(register_read=other, register_second_read=a)
            rows.append(StateTransition(x, 0, state(0), Signal(), i, 0))

        class Scores:
            def q_values(self, s):
                return np.array([1., 0.]) if s.info["register_read"] == b else np.array([4., 3.])

        scores = Scores()
        mapping.review(scores, rows)
        self.assertEqual(mapping.second_effects[q, a], 0.)
        scores.q_values = lambda s: (np.array([1., 0.]) if s.info["register_read"] == b
                                     else np.array([3., 4.]))
        mapping.review(scores, rows * 4)
        self.assertAlmostEqual(mapping.second_effects[q, a], 1/3)
        self.assertNotIn((q, b), mapping.second_effects)
        self.assertFalse(mapping.relevance)

    def test_paired_replay_and_frozen_ablation(self):
        m = build(RegisterConfig(second="adaptive"))
        rows = m.collect_round(6*40)
        with patch.object(RegisterSession, "decide", side_effect=AssertionError):
            encoded = m.fit(rows)
        self.assertTrue(any(t.info["register_step"].second_read for t in rows))
        for i, (raw, row) in enumerate(zip(rows, encoded)):
            step = raw.info["register_step"]
            self.assertEqual(row.state.info["register_second_read"], step.second_read)
            expected = () if row.signal.done else rows[i+1].info["register_step"].second_read
            self.assertEqual(row.next_state.info["register_second_read"], expected)
            if step.second_read:
                self.assertNotEqual(step.source, step.second_source)
                self.assertLess(step.second_source, row.step)
                self.assertFalse(step.written)
        mapping = m.value.state_map
        for mode in ("disabled", "always", "spare", "adaptive"):
            for budget in range(3):
                mapping.config = replace(mapping.config, second=mode, budget=budget)
                saved = pickle.dumps(mapping)
                events = []
                m.evaluate(4, register_trace=events.append)
                self.assertEqual(pickle.dumps(mapping), saved)
                self.assertEqual(len(events), 24)
                self.assertTrue(all(t.operations <= budget for t in events))
                if mode == "always" and budget == 2:
                    self.assertEqual(sum(bool(t.second_read) for t in events), 16)
                if mode == "disabled":
                    self.assertFalse(any(t.second_read for t in events))
        self.assertEqual(len(m.experience_tree.frames), len(rows))

    def test_internal_step_budget_and_single_external_commit(self):
        for budget in range(3):
            m = build(RegisterConfig(budget=budget))
            traces = []
            rows = m.collect_round(48, register_trace=traces.append)
            self.assertEqual(len(traces), len(rows))
            self.assertEqual(len(m.experience_tree.frames), len(rows))
            for trace, row in zip(traces, rows):
                self.assertEqual(trace.before, (row.episode, row.step))
                self.assertLessEqual(int(trace.written) + bool(trace.read), budget)
                self.assertLessEqual(len(trace.retained), 2)
                self.assertEqual(bool(trace.read), trace.source is not None)
                if trace.read:
                    self.assertLess(trace.source, row.step)
                if row.step == 0:
                    self.assertIsNone(trace.source)
                self.assertEqual(row.history.size, min(row.step, m.config.max_history))
                self.assertIn(row.action, m.action_space)
            self.assertEqual(sum(bool(t.read) for t in traces) > 0, budget > 0)

    def test_replay_uses_the_old_reads_without_running_another_decision(self):
        m = build(experience_frame_window=8)
        replay = m.experience_tree.replay_window(48)
        rows = m.collect_round(60)
        replay.extend(rows)
        with patch.object(RegisterSession, "decide", side_effect=AssertionError):
            encoded = m.fit(list(replay))
            m.value.state_map.config = RegisterConfig(budget=0)
            repeated = m.encode_transitions(list(replay))
        self.assertTrue(any(x.state.info["register_read"] for x in encoded))
        for index, (a, b) in enumerate(zip(encoded, repeated)):
            self.assertEqual(a.state.info["register_read"], b.state.info["register_read"])
            expected = () if a.signal.done else encoded[index+1].state.info["register_read"]
            self.assertEqual(a.next_state.info["register_read"], expected)
            self.assertEqual(a.state.dim, 4)
        self.assertEqual(len(m.experience_tree.frames), len(rows))

    def test_read_and_retention_are_different_operations(self):
        mapping = DecisionRegisters(RegisterConfig(), [(0, 0)])
        session = mapping.episode(0)
        _, first = session.decide(state(4))
        _, second = session.decide(state(7))
        query = ((0, 0, 9.),)
        mapping.queries.add(query)
        mapping.relevance[query, first.query[0]] = 1.
        mapping.retention = {first.query[0]: .1, second.query[0]: .8, query[0]: .9}
        source = state(9)
        active, event = session.decide(source)
        self.assertEqual(event.source, 0)
        self.assertEqual(active.info["register_read"], first.query)
        self.assertEqual(event.evicted, 0)
        self.assertEqual(set(event.retained), {1, 2})
        self.assertNotIn("register_read", source.info)
        np.testing.assert_array_equal(active.vector, source.vector)
        _, later = session.decide(state(2))
        self.assertFalse(later.read)
        self.assertFalse(later.written)
        self.assertEqual(later.retained, event.retained)

    def test_only_distinct_real_reads_affect_credit_and_common_shift_cancels(self):
        mapping = DecisionRegisters(RegisterConfig(), [(0, 0), (1, 0)])
        class Scores:
            def q_values(self, s):
                x = s.info["register_read"][0][2]
                return np.array([x, x])
        rows = []
        for i in range(3):
            x = state(1, 2)
            x.info["register_read"] = ((0, 0, i), (1, 0, 12))
            rows.append(StateTransition(x, 0, state(0, 0), Signal(), i, 0))
        mapping.review(Scores(), rows)
        self.assertEqual(mapping.effect(((0, 0, 1),)), 0.)
        self.assertNotIn((1, 0, 12), mapping.retention)
        scores = Scores()
        scores.q_values = lambda s: np.array([s.info["register_read"][0][2], 0.])
        mapping.review(scores, rows)
        learned = mapping.relevance.copy()
        self.assertGreater(mapping.effect(((0, 0, 0),)), 0.)
        unseen = ((0, 0, 99.),)
        self.assertGreater(mapping.effect(((0, 0, 0),), unseen), 0.)
        mapping.config = replace(mapping.config, backoff=False)
        self.assertEqual(mapping.effect(((0, 0, 0),), unseen), 0.)
        mapping.review(scores, rows * 3)
        self.assertEqual(learned, mapping.relevance)

    def test_evaluation_reuses_learned_content_without_writing_training_state(self):
        m = build()
        m.fit(m.collect_round(6*192))
        mapping = m.value.state_map
        saved = pickle.dumps(mapping)
        trace = []
        active = m.evaluate(64, register_trace=trace.append)
        self.assertEqual(saved, pickle.dumps(mapping))
        self.assertEqual(len(m.experience_tree.frames), 6*192)
        self.assertTrue(all(not t.exploring for t in trace))
        self.assertGreater(sum(t.source == 0 for t in trace[5::6]), 32)
        mapping.config = replace(mapping.config, placement="fifo")
        self.assertGreater(active["success_rate"], m.evaluate(64)["success_rate"])

    def test_bad_settings_and_unsupported_paths(self):
        for options in (dict(slots=0), dict(budget=3), dict(scope="invalid"),
                        dict(placement="invalid"), dict(second="invalid"),
                        dict(min_effect=float("nan"))):
            with self.assertRaises(ValueError):
                RegisterConfig(**options)
        with self.assertRaises(ValueError):
            build_reference_q_system(CueDelayWalk, registers=RegisterConfig(), lookahead=True)
