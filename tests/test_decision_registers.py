import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from core.arch import (
    OperationCandidate, RegisterConfig, State, StateTransition, Signal,
    SystemConfig,
)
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
    def test_adaptive_round_residual_uses_projected_actions_and_terminal_mask(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=True),
                  adaptive_rounds=True, min_rounds=1, max_rounds=1, steps_per_round=120)
        self.assertTrue(np.isfinite(m.run()[0]["value_residual"]))
        encoded = m.encode_transitions(m.collect_round(24))
        projected = m.value.state_map.reinterpret(encoded)
        v = m.value
        v.risk_weight, v.goal_bonus = .25, .5
        errors, values = [], []
        for t in projected:
            q = v.q_values(t.state)[t.action]
            y = t.signal.dopamine - .25 * t.signal.pain
            if t.signal.done:
                y += .5 * t.signal.dopamine
            else:
                y += v.gamma * v.q_values(t.next_state).max()
            errors.append(abs(y - q))
            values.append(abs(q))
        self.assertAlmostEqual(v.bellman_residual(projected),
                               np.mean(errors)/max(1., np.mean(values)))

    def test_reinterpret_retains_original_decisions_and_restores_successors(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=True), experience_frame_window=4)
        replay = m.experience_tree.replay_window(96)
        rows = m.collect_round(96)
        replay.extend(rows)
        original = pickle.dumps(rows)
        encoded = m.fit(list(replay))
        mapping = m.value.state_map
        saved = pickle.dumps(mapping)
        view = mapping.reinterpret(encoded)
        self.assertEqual(pickle.dumps(rows), original)
        self.assertEqual(pickle.dumps(mapping), saved)
        self.assertEqual(len(view), len(rows))
        self.assertEqual(len(m.experience_tree.frames), len(rows))
        for i, (old, new) in enumerate(zip(encoded, view)):
            self.assertNotIn("register_view", old.state.info)
            self.assertEqual((new.episode, new.step, new.action, new.signal),
                             (old.episode, old.step, old.action, old.signal))
            np.testing.assert_array_equal(new.history, old.history)
            np.testing.assert_array_equal(new.state.vector, old.state.vector)
            fact = new.state.info["register_step"]
            self.assertEqual(fact, rows[i].info["register_step"])
            self.assertEqual(fact.version, 0)
            self.assertEqual(new.state.info["register_q"], (0., 0.))
            event = new.state.info["register_view"]
            self.assertEqual(event.before, fact.before)
            self.assertEqual(event.version, 1)
            self.assertFalse(event.exploring)
            self.assertEqual(event.policy, mapping.config)
            self.assertEqual(new.state.info["register_read"], event.read)
            after = None if old.signal.done else view[i+1].state.info["register_view"]
            self.assertEqual(new.next_state.info["register_view"], after)
            self.assertEqual(new.next_state.info["register_read"], after.read if after else ())
            self.assertEqual(new.next_state.info["register_second_read"],
                             after.second_read if after else ())
        with self.assertRaisesRegex(ValueError, "operation credit"):
            mapping.review(m.value, view)
        with self.assertRaisesRegex(ValueError, "factual"):
            mapping.reinterpret(view)
        new_rows = m.collect_round(6)
        self.assertEqual(new_rows[0].info["register_step"].version, 1)
        self.assertEqual(new_rows[0].info["register_q"],
                         tuple(m.value.q_values(m.encode_transitions(new_rows)[0].state)))

    def test_prefix_integrity_and_partial_replay(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=True))
        rows = m.collect_round(60)
        encoded = m.fit(rows)
        mapping = m.value.state_map
        full = mapping.reinterpret(encoded)
        prefix = mapping.reinterpret(encoded[:4])
        self.assertEqual(prefix[-1].next_state.info["register_view"],
                         full[4].state.info["register_view"])
        self.assertEqual(prefix[1].state.info["register_view"], full[1].state.info["register_view"])
        tail = mapping.reinterpret(encoded[2:])
        self.assertTrue(all("register_view" not in x.state.info for x in tail[:4]))
        self.assertIn("register_view", tail[4].state.info)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            mapping.reinterpret(encoded[:2] * 2)
        with self.assertRaisesRegex(ValueError, "terminal"):
            mapping.reinterpret([replace(encoded[0], signal=Signal(done=True)), encoded[1]])
        with self.assertRaisesRegex(ValueError, "successor"):
            mapping.reinterpret([replace(encoded[0], next_state=encoded[0].state), encoded[1]])

    def test_only_factual_history_changes_register_policy(self):
        actual = build(RegisterConfig(second="adaptive"))
        other = build(RegisterConfig(second="adaptive", reinterpret=True))
        for _ in range(2):
            rows = actual.collect_round(6*48)
            actual.fit(rows)
            encoded = other.fit(rows)
            a, b = actual.value.state_map, other.value.state_map
            self.assertEqual(a.relevance, b.relevance)
            self.assertEqual(a.retention, b.retention)
            self.assertEqual(a.second_effects, b.second_effects)
            self.assertEqual(a.version, b.version)
            self.assertFalse(any("register_view" in x.state.info for x in encoded))
            np.testing.assert_allclose(actual.value.weights, other._register_evidence.weights)
            np.testing.assert_allclose(actual.world.weights, other.world.weights)
            self.assertFalse(np.shares_memory(other.value.weights[0],
                                              other._register_evidence.weights[0]))
        self.assertIsNone(actual._register_evidence)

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

    def test_adaptive_pair_effect_uses_projected_query(self):
        mapping = DecisionRegisters(
            RegisterConfig(scope="adaptive", second="adaptive"), [(0, 0), (1, 0)],
        )
        a = ((1, 0, 1.),)
        b = ((1, 0, 2.),)
        c = ((1, 0, 3.),)
        rows = []
        for episode, other in enumerate((b, c)):
            x = state(float(episode), 5.)
            x.info.update(register_read=other, register_second_read=a)
            rows.append(StateTransition(x, 0, state(0., 0.), Signal(), episode, 0))

        class Scores:
            def q_values(self, s):
                return (np.array([1., 0.]) if s.info["register_read"] == b
                        else np.array([0., 1.]))

        mapping.review(Scores(), rows)
        projected = ((1, 0, 5.),)
        raw = ((0, 0, 0.), (1, 0, 5.))
        self.assertEqual(mapping.query_axes, {(1, 0)})
        self.assertIn((projected, a), mapping.second_effects)
        self.assertNotIn((raw, a), mapping.second_effects)
        score = mapping.second_effects[projected, a]
        self.assertGreater(score, 0.)
        self.assertEqual(mapping.second_effect(raw, a), score)
        self.assertTrue(mapping.fitted)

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

    def test_reinterpret_evidence_copies_weights_before_fitting(self):
        m = build(RegisterConfig(second="adaptive", reinterpret=False,
                                 feedback="observe"))
        rows = m.collect_round(6 * 8)
        m.fit(rows)
        before = [column.copy() for column in m.value.weights]
        target_before = [column.copy() for column in m.value.target_weights]
        m.value.state_map.config = replace(
            m.value.state_map.config, reinterpret=True,
        )
        # Empty value rows force reinterpret to exit before refitting value;
        # establishing the evidence copy must not mutate value weights.
        m.fit(rows, value_rows=[])
        self.assertIsNotNone(m._register_evidence)
        for old, new in zip(before, m.value.weights):
            np.testing.assert_array_equal(old, new)
        for old, new in zip(target_before, m.value.target_weights):
            np.testing.assert_array_equal(old, new)
        for value, evidence in zip(m.value.weights,
                                   m._register_evidence.weights):
            self.assertFalse(np.shares_memory(value, evidence))

    def test_self_observed_control_uses_canonical_runtime_operations(self):
        reg = DecisionRegisters(
            RegisterConfig(
                self_observed_control=True, slots=2, budget=2, exploration=0.,
            ),
            [(0, 0)], action_space=(0, 1),
        )
        policy = reg.self_observed_policy
        session = reg.episode(0)
        policy.coef["write"][0] = 10.
        active, event = session.decide(state(1.))
        self.assertTrue(event.written)
        self.assertEqual(event.operation_trace, (OperationCandidate.write(),))
        self.assertEqual(event.operations, 1)
        self.assertEqual(event.retained, (0,))
        self.assertEqual(active.info["register_read"], ())
        policy.coef["read"][0] = 20.
        active, event = session.decide(state(2.))
        self.assertEqual(event.read, ((0, 0, 1.),))
        self.assertEqual(event.source, 0)
        self.assertEqual(event.operation_trace, (OperationCandidate.read(0),))
        self.assertEqual(event.operations, 1)
        self.assertEqual(active.info["register_read"], event.read)
        policy.coef["merge"][0] = 30.
        active, event = session.decide(state(3.))
        self.assertTrue(event.derived)
        self.assertEqual(event.derived, ((1, 0, 4.),))
        self.assertEqual(event.evicted, 0)
        self.assertEqual(event.operation_trace, (OperationCandidate.merge(0),))
        self.assertEqual(event.operation_trace[0].cost, event.operations)
        self.assertEqual(event.operations, 2)
        self.assertEqual(event.retained, (2,))

    def test_self_observed_merge_reaches_both_prediction_heads(self):
        reg = DecisionRegisters(
            RegisterConfig(self_observed_control=True, slots=1, exploration=0.),
            [(0, 0), (1, 0)], quadratic=False,
        )
        policy = reg.self_observed_policy
        for second, expected in [((3., 4.), (4., 6.)), ((6., 7.), (7., 9.))]:
            session = reg.episode(0)
            for name, inputs in (("write", (1., 2.)), ("merge", second),
                                 ("read", (0., 0.))):
                for kind, coef in policy.coef.items():
                    coef[0] = float(kind == name)
                active, event = session.decide(state(*inputs))
                self.assertEqual(event.operation_trace[0].kind, name)
            self.assertEqual(event.source, 1)
            self.assertEqual(tuple(x for _, _, x in event.read), expected)
            # Current state, read presence and values, then the intercept.
            features = [0., 0., 1., *expected, 1.]
            np.testing.assert_array_equal(reg.transform(active), features)
            np.testing.assert_array_equal(reg._self_supervised_features(active), features)

    def test_self_observed_execution_is_separate_from_delayed_credit(self):
        reg = DecisionRegisters(
            RegisterConfig(self_observed_control=True, slots=1, budget=1),
            [(0, 0)],
        )
        policy = reg.self_observed_policy
        session = reg.episode(0)
        active, event = session.decide(state(1.))
        self.assertTrue(event.written)
        x = policy.last_features.copy()
        self.assertEqual(policy.executions, 0)
        session.settle_self_supervised(active, 0, [1.])
        session.settle_self_supervised(active, 0, [1.])
        self.assertEqual(policy.executions, 1)
        self.assertEqual(policy.observations, 0)
        self.assertEqual(policy.updates["write"], 0)
        np.testing.assert_array_equal(policy.inverse["write"], np.eye(policy.width))
        visited = policy.execution_inverse["write"].copy()
        self.assertLess(x @ visited @ x, x @ x)

        # Only a real later read supplies a target for the earlier write.
        reg.observation_weight = np.array([[0.], [0.], [1.], [0.]])
        active, event = session.decide(state(1.))
        self.assertEqual(event.source, 0)
        self.assertEqual(session.settle_self_supervised(active, 0, [1.]), 1.)
        self.assertEqual(policy.executions, 2)
        self.assertEqual(policy.updates["write"], 1)
        np.testing.assert_array_equal(policy.execution_inverse["write"], visited)

    def test_self_observed_repeated_writes_do_not_starve_reads(self):
        m = build(RegisterConfig(self_observed_control=True))
        policy = m.value.state_map.self_observed_policy
        history = []
        for iteration in range(5):
            before = policy.observations
            rows = m.collect_round(6 * 32)
            history.extend(rows)
            if iteration >= 2:
                events = [row.info["register_step"] for row in rows]
                self.assertTrue(any(event.read for event in events))
                self.assertGreater(policy.observations, before)
            m.fit(history)

    def test_self_observed_control_settles_prediction_gain_and_reuse(self):
        reg = DecisionRegisters(
            RegisterConfig(
                self_observed_control=True, slots=1, budget=2, exploration=0.,
            ),
            [(0, 0)], action_space=(0, 1),
        )
        # Feature layout: raw, [present, value], action one-hot, bias.
        weight = np.zeros((6, 1))
        weight[2, 0] = 1.0
        reg.observation_weight = weight
        policy = reg.self_observed_policy
        session = reg.episode(0)
        policy.coef["write"][0] = 10.
        _, write_event = session.decide(state(1.))
        self.assertTrue(write_event.written)
        policy.coef["read"][0] = 10.
        state_after, read_event = session.decide(state(1.))
        self.assertEqual(read_event.operation_trace, (OperationCandidate.read(0),))
        self.assertEqual(read_event.source, 0)
        gain = session.settle_self_supervised(
            state_after, 0, np.asarray([1.0]), discount=.5,
        )
        self.assertAlmostEqual(gain, 1.0)
        self.assertIsNone(policy.pending)
        self.assertEqual(policy.updates["read"], 1)
        self.assertEqual(policy.updates["write"], 1)
        self.assertEqual(policy.observations, 2)

    def test_self_observed_control_end_to_end_and_frozen_evaluation(self):
        m = build(RegisterConfig(
            self_observed_control=True, slots=2, budget=2, exploration=.25,
        ))
        rows = m.collect_round(6 * 8)
        m.fit(rows)
        reg = m.value.state_map
        self.assertIsNotNone(reg.observation_weight)
        self.assertEqual(reg.self_observed_policy.observations, 0)
        more = m.collect_round(6 * 8)
        self.assertGreater(reg.self_observed_policy.observations, 0)
        self.assertTrue(
            all("register_self_supervised_gain" in row.info for row in more)
        )
        self.assertTrue(any(
            row.info["register_self_supervised_gain"] is not None
            for row in more
        ))
        saved = pickle.dumps((
            reg.self_observed_policy.coef,
            reg.self_observed_policy.inverse,
            reg.self_observed_policy.execution_inverse,
            reg.self_observed_policy.executions,
            reg.observation_weight,
        ))
        m.evaluate(2)
        self.assertEqual(saved, pickle.dumps((
            reg.self_observed_policy.coef,
            reg.self_observed_policy.inverse,
            reg.self_observed_policy.execution_inverse,
            reg.self_observed_policy.executions,
            reg.observation_weight,
        )))

    def test_self_observed_control_validation(self):
        for change in (
            dict(second="adaptive"), dict(feedback="observe"),
            dict(reinterpret=True), dict(explore_pairs=True),
            dict(accumulate=True),
        ):
            with self.assertRaises(ValueError):
                RegisterConfig(self_observed_control=True, **change)
        reg = DecisionRegisters(
            RegisterConfig(self_observed_control=True, budget=0), [(0, 0)],
        )
        _, event = reg.episode(0).decide(state(1.))
        self.assertEqual(event.operations, 0)
        self.assertEqual(event.operation_trace, (OperationCandidate.bypass(),))

    def test_bad_settings_and_unsupported_paths(self):
        for options in (dict(slots=0), dict(budget=3), dict(scope="invalid"),
                        dict(placement="invalid"), dict(second="invalid"),
                        dict(min_effect=float("nan"))):
            with self.assertRaises(ValueError):
                RegisterConfig(**options)
        with self.assertRaises(ValueError):
            build_reference_q_system(CueDelayWalk, registers=RegisterConfig(), lookahead=True)
