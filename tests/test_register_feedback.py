from dataclasses import replace
import pickle
import unittest

from core.arch import RegisterConfig, Signal
from core.arch.decision_registers import DecisionRegisters
from core.arch.register_feedback import RegisterFeedback, ResidualStats, operation_predictions
from tests.test_decision_registers import build, state


class RegisterFeedbackTests(unittest.TestCase):
    def test_common_peer_query_and_action_required_for_comparison(self):
        f = RegisterFeedback()
        f.conditioned["peer", "new"] = {
            ("q", 0): ResidualStats(4, 2.), ("q", 1): ResidualStats(1, 9.),
            ("absent", 0): ResidualStats(2, -3.)}
        f.conditioned["peer", "old"] = {("q", 0): ResidualStats(2, .2)}
        f.conditioned["else", "old"] = {("q", 1): ResidualStats(1, -9.)}
        self.assertEqual(f.replacement("new", "old", ["else"]), (0., 0))
        gain, matched = f.replacement("new", "old", ["peer", "peer"])
        self.assertEqual(matched, 2)
        self.assertAlmostEqual(gain, (.5 - .1) * 2/3)
        self.assertAlmostEqual(f.replacement("old", "new", ["peer"])[0], -gain)
        self.assertEqual(f.replacement("old", "new", ["peer"], pooled=True), (0., 0))

    def test_surviving_peer_can_reverse_which_record_is_replaced(self):
        mapping = DecisionRegisters(RegisterConfig(second="adaptive", feedback="paired"),
                                    [(0, 0)])
        a, b, incoming = [((0, 0, float(i)),) for i in (1, 2, 3)]
        mapping.retention = {a[0]: .5, b[0]: .3, incoming[0]: .4}
        def decide():
            session = mapping.episode(0)
            for i in (1, 2, 3):
                _, step = session.decide(state(i))
            return step

        old = decide()
        self.assertEqual((old.evicted, old.matched_support), (1, 0))
        statistics = mapping.feedback.conditioned
        statistics[b, a] = {("q", 0): ResidualStats(3, 0.)}
        statistics[b, incoming] = {("q", 0): ResidualStats(3, 1.2)}
        new = decide()
        self.assertEqual((new.proposed_victim, new.evicted, new.matched_support), (0, 0, 3))
        self.assertAlmostEqual(new.replacement_delta, .3)
        self.assertAlmostEqual(new.write_gain, .2)
        self.assertEqual(set(new.retained), {1, 2})
        # Changing the comparison mode cannot affect the stored contrast.
        mapping.config = replace(mapping.config, feedback="observe")
        self.assertEqual(decide().evicted, 1)

    def fixture(self):
        m = build(RegisterConfig(second="always", feedback="both"), gamma=.5)
        rows = m.collect_round(6)
        # Two writes, then an actual double read at the end. Earlier
        # estimates are deliberately absent to isolate this one settlement.
        rows[-1].signal = Signal(dopamine=1., done=True)
        rows[-1].info["register_predictions"] = (.2, .8, .5)
        rows[-1].info["register_supported"] = (True, True, True)
        return m, m.encode_transitions(rows)

    def test_signed_credit_follows_committed_sources_once(self):
        m, rows = self.fixture()
        feedback = RegisterFeedback.review(rows*2, m.value)
        self.assertEqual(feedback.settled, 1)
        last = rows[-1].state.info["register_step"]
        self.assertAlmostEqual(feedback.final_abs_error, .5)
        first = feedback.first[last.query, last.read]
        second = feedback.second[last.query, last.read]
        self.assertAlmostEqual(first.gain, .3)
        self.assertAlmostEqual(second.gain, -.15)
        self.assertEqual((first.improved, second.worsened), (1, 1))
        self.assertAlmostEqual(feedback.writes[last.read].gain,
                               .3 * .5**(5-last.source))
        self.assertAlmostEqual(feedback.writes[last.second_read].gain,
                               -.15 * .5**(5-last.second_source))
        self.assertEqual(len(feedback.writes), 2)
        self.assertEqual(first.support, 1)
        self.assertAlmostEqual(first.correction, .15)
        group = feedback.conditioned[last.read, last.second_read]
        paired = group[last.query, rows[-1].action]
        self.assertEqual(paired.support, 1)
        self.assertAlmostEqual(paired.gain, feedback.writes[last.second_read].gain)
        self.assertNotIn((last.second_read, last.read), feedback.conditioned)
        self.assertEqual(feedback.pooled[None, last.second_read], group)

    def test_repeated_reads_share_one_write_and_one_real_target_per_step(self):
        m, rows = self.fixture()
        rows[-2].state.info["register_predictions"] = (0., .5, .5)
        rows[-2].state.info["register_supported"] = (True, True, True)
        feedback = RegisterFeedback.review(rows, m.value)
        self.assertEqual(feedback.settled, 2)
        self.assertTrue(all(s.support == 1 for s in feedback.writes.values()))
        step = rows[-2].state.info["register_step"]
        self.assertAlmostEqual(feedback.first[step.query, step.read].gain, .25)

    def test_unsupported_prefixes_neither_reward_nor_punish(self):
        m, rows = self.fixture()
        rows[-1].state.info["register_supported"] = (True, False, True)
        feedback = RegisterFeedback.review(rows, m.value)
        self.assertEqual((feedback.missing_first, feedback.missing_second), (1, 1))
        self.assertFalse(feedback.first or feedback.second or feedback.writes)
        self.assertFalse(feedback.conditioned or feedback.pooled)
        rows[-1].state.info["register_supported"] = (False, True, True)
        feedback = RegisterFeedback.review(rows, m.value)
        self.assertEqual((feedback.missing_first, feedback.missing_second), (1, 0))
        self.assertEqual(len(feedback.writes), 1)
        self.assertIn(rows[-1].state.info["register_step"].second_read, feedback.writes)

    def test_incomplete_and_reconstructed_history_cannot_earn_credit(self):
        m, rows = self.fixture()
        for tail in (rows[1:], rows[:-1], rows[:1]+rows[2:]):
            result = RegisterFeedback.review(tail, m.value)
            self.assertEqual((result.incomplete, result.settled), (1, 0))
            self.assertFalse(result.writes)
        shadow = m.value.state_map.reinterpret(rows)
        with self.assertRaisesRegex(ValueError, "factual"):
            RegisterFeedback.review(shadow, m.value)
        info = rows[-1].state.info
        info["register_step"] = replace(info["register_step"], version=123)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            RegisterFeedback.review(rows, m.value)

    def test_action_specific_predictions_frozen_before_feedback(self):
        m, rows = self.fixture()
        x = rows[-1].state
        event = x.info["register_step"]
        class Value:
            action_space = (5, 8)

            def q_values(self, state):
                return (99., 1. if state.info["register_read"] else 0.)

        self.assertEqual(operation_predictions(Value(), x, event, (99., 2.), 8),
                         (0., 1., 2.))
        self.assertEqual(x.info["register_second_read"], event.second_read)

    def test_configured_feedback_evidence_can_end_cold_start(self):
        mapping = DecisionRegisters(
            RegisterConfig(second="adaptive", feedback="read"), [(0, 0)],
        )
        mapping.feedback.first[((0, 0, 1.),), ((0, 0, 2.),)] = ResidualStats(2, 1.)
        self.assertTrue(mapping._feedback_ready())
        mapping.config = replace(mapping.config, feedback="observe")
        self.assertFalse(mapping._feedback_ready())

    def test_feedback_is_opt_in_and_evaluation_never_learns(self):
        m = build(RegisterConfig(second="adaptive", feedback="observe", reinterpret=True))
        initial = m.collect_round(6*80)
        self.assertFalse(any("register_predictions" in t.info for t in initial))
        m.fit(initial)
        more = m.collect_round(6*30)
        for t, encoded in zip(more, m.encode_transitions(more)):
            event = t.info["register_step"]
            forecasts = t.info["register_predictions"]
            self.assertEqual(len(forecasts), 1 + bool(event.read) + bool(event.second_read))
            self.assertEqual(forecasts[-1],
                             m._register_evidence.q_values(encoded.state)[m.action_space.index(t.action)])
            self.assertEqual(t.info["register_q"], tuple(m.value.q_values(encoded.state)))
        m.fit(initial + more)
        mapping = m.value.state_map
        self.assertEqual(mapping.feedback.settled, len(more))
        self.assertTrue(mapping.feedback.writes)
        for binding, stats in mapping.feedback.writes.items():
            self.assertEqual(mapping.effect(binding), mapping._contrast(binding, None))
        mapping.config = replace(mapping.config, feedback="both")
        for binding, stats in mapping.feedback.writes.items():
            self.assertAlmostEqual(mapping.effect(binding),
                                   mapping._contrast(binding, None) + stats.correction)
        saved = pickle.dumps(mapping)
        m.evaluate(20)
        self.assertEqual(saved, pickle.dumps(mapping))
        with self.assertRaises(ValueError):
            RegisterConfig(feedback="invalid")
