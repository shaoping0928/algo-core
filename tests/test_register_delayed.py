from dataclasses import replace
import pickle
import unittest

from core.arch import RegisterConfig, Signal, StateTransition
from core.arch.decision_registers import RegisterStep
from core.arch.register_feedback import DelayedCredit
from tests.test_decision_registers import build, state


def atoms(x):
    return ((0, 0, float(x)),)


def episode(number, x, y, *, action=0, both=False, twice=False, peer=None, read_last=True):
    rows = []
    peer = x+10 if peer is None else peer
    for t, symbol in enumerate((x, peer, 42 if twice else 43, 42)):
        read = (t == 3 and read_last) or (t == 2 and twice)
        step = RegisterStep(
            (number, t), atoms(symbol), atoms(x) if read else (), 0 if read else None,
            t < 2, None, (0,) if t == 0 else (0, 1), 0., 0., False,
            atoms(peer) if read and both else (), 1 if read and both else None)
        s = state(symbol)
        s.info.update(register_step=step, register_read=step.read, register_second_read=step.second_read)
        if rows:
            rows[-1].next_state = s
        rows.append(StateTransition(s, action, s, Signal(dopamine=y if read or t == 3 else 0., done=t == 3),
                                    number, t))
    return rows


class DelayedTests(unittest.TestCase):
    def setUp(self):
        self.m = build(RegisterConfig(feedback="delayed", second="adaptive", reinterpret=True),
                       gamma=.5)
        self.value = self.m.value
        self.key = atoms(42), atoms(1)

    def test_selecting_reads_cannot_make_a_constant_observation_informative(self):
        rows = sum((episode(i, 1, i % 2, read_last=bool(i % 2)) for i in range(20)), [])
        self.assertGreater(DelayedCredit.review(rows, self.value).writes[atoms(1)], 0.)
        for mode in ("history", "joint"):
            result = DelayedCredit.review(rows, self.value, conditioning=mode)
            self.assertEqual(result.access[self.key].support, 10)
            self.assertEqual(result.access[self.key].gain, 0.)
            self.assertFalse(result.writes)
            self.assertEqual(result, DelayedCredit.review(rows[::-1]+rows, self.value, conditioning=mode))

    def test_redundant_peer_removes_storage_gain_only_on_actual_double_reads(self):
        rows = sum((episode(i, i%2, i%2, both=True) for i in range(24)), [])
        history = DelayedCredit.review(rows, self.value, conditioning="history")
        joint = DelayedCredit.review(rows, self.value, conditioning="joint")
        self.assertGreater(history.writes[atoms(1)], 0.)
        self.assertEqual(history.access, joint.access)
        self.assertEqual(joint.paired, 44)
        self.assertFalse(joint.writes)
        single = sum((episode(i, i%2, i%2) for i in range(24)), [])
        self.assertEqual(DelayedCredit.review(single, self.value, conditioning="history"),
                         DelayedCredit.review(single, self.value, conditioning="joint"))

    def test_conditional_credit_recovers_complementary_contents(self):
        rows = []
        for i in range(64):
            x, p = i%2, (i//2)%2
            rows.extend(episode(i, x, x ^ p, both=True, peer=10+p))
        hist = DelayedCredit.review(rows, self.value, conditioning="history")
        joint = DelayedCredit.review(rows, self.value, conditioning="joint")
        self.assertGreater(joint.storage[self.key].gain, hist.storage[self.key].gain)
        self.assertGreater(joint.writes[atoms(1)], 0.)
        self.assertGreater(joint.writes[atoms(10)], 0.)
        self.assertGreater(joint.missing_pair, 0)
        self.assertEqual(joint.access, hist.access)

    def test_match_excludes_current_future_and_same_episode_occurrences(self):
        from core.arch.register_feedback import _PrefixOutcomes
        prior = _PrefixOutcomes()
        prior.add({atoms(1): 2}, 2, 1.)
        prior.add({atoms(1): 3}, 2, 0.)
        self.assertIsNone(prior.gain(1., atoms(1)))
        prior.add({atoms(1): 0}, 2, 1.)
        self.assertAlmostEqual(prior.gain(1., atoms(1)), 1/6)
        for mode in ("history", "joint"):
            rows = episode(0, 1, 1, twice=True) + episode(1, 1, 1, action=1, twice=True)
            self.assertFalse(DelayedCredit.review(rows, self.value, conditioning=mode).access)

    def test_joint_policy_end_to_end_and_frozen_replay(self):
        m = build(RegisterConfig(feedback="joint", second="adaptive", reinterpret=True))
        rows = m.collect_round(96*6)
        encoded = m.fit(rows)
        reg = m.value.state_map
        self.assertGreater(reg.delayed.paired, 0)
        self.assertEqual(reg.delayed, DelayedCredit.review(encoded, m.value, conditioning="joint"))
        with self.assertRaisesRegex(ValueError, "factual"):
            DelayedCredit.review(reg.reinterpret(encoded), m.value, conditioning="joint")
        saved = pickle.dumps(reg)
        m.evaluate(12)
        self.assertEqual(saved, pickle.dumps(reg))

    def test_forecasts_are_from_earlier_episodes_for_the_same_action(self):
        rows = episode(0, 1, 1, twice=True)
        self.assertFalse(DelayedCredit.review(rows, self.value).access)
        rows = episode(0, 1, 1) + episode(1, 2, 0) + episode(2, 1, 1, action=1)
        self.assertFalse(DelayedCredit.review(rows, self.value).access)
        rows += episode(3, 1, 1)
        result = DelayedCredit.review(rows, self.value)
        # Prior .5, conditional .75, access and write share the .25 improvement.
        self.assertAlmostEqual(result.access[self.key].gain, .125)
        self.assertEqual(result.access[self.key].correction, 0.)
        self.assertAlmostEqual(result.storage[self.key].gain, .125 * .5**3)
        self.assertEqual(result, DelayedCredit.review(list(reversed(rows))*2, self.value))
        rows += episode(4, 1, 1)
        self.assertGreater(DelayedCredit.review(rows, self.value).writes[atoms(1)], 0.)

    def test_both_reads_are_discounted_from_their_own_sources(self):
        rows = sum((episode(i, x, y, both=True) for i, (x, y) in
                    enumerate(((1, 1), (2, 0), (1, 0)))), [])
        result = DelayedCredit.review(rows, self.value)
        for x, lag in [(1, 3), (11, 2)]:
            key = atoms(42), atoms(x)
            self.assertAlmostEqual(result.access[key].gain, -.0625)
            self.assertAlmostEqual(result.storage[key].gain, -.0625 * .5**lag)
        rows += episode(3, 1, 0, both=True)
        self.assertLess(DelayedCredit.review(rows, self.value).writes[atoms(1)], 0.)

    def test_repeated_consumption_one_source_and_no_unused_credit(self):
        rows = episode(0, 1, 1) + episode(1, 2, 0) + episode(2, 1, 1, twice=True)
        result = DelayedCredit.review(rows, self.value)
        self.assertEqual(result.access[self.key].support, 2)
        self.assertEqual(result.storage[self.key].support, 1)
        self.assertAlmostEqual(result.storage[self.key].gain, .125*(.5**2+.5**3))
        self.assertNotIn((atoms(42), atoms(11)), result.storage)

    def test_actual_double_reads_can_end_cold_start(self):
        rows = sum((episode(i, i%2, i%2, both=True) for i in range(16)), [])
        reg = self.value.state_map
        reg.review(self.value, rows)
        self.assertFalse(reg.relevance)
        self.assertTrue(reg.fitted)
        self.assertGreater(reg.effect(atoms(1)), 0.)
        self.assertGreater(reg.effect(atoms(1), atoms(42)), 0.)
        reg.config = replace(reg.config, feedback="delayed_write")
        self.assertEqual(reg.effect(atoms(1), atoms(42)), 0.)
        self.assertGreater(reg.effect(atoms(1)), 0.)
        reg.config = replace(reg.config, feedback="observe")
        reg.review(self.value, rows)
        self.assertFalse(reg.fitted)
        self.assertEqual(reg.effect(atoms(1)), 0.)

    def test_invalid_unconfirmed_and_nonfactual_histories(self):
        rows = episode(0, 1, 1)
        for part in [rows[:-1], rows[1:], rows[::2]]:
            self.assertEqual(DelayedCredit.review(part, self.value).incomplete, 1)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            DelayedCredit.review(rows + [replace(rows[-1], action=1)], self.value)
        with self.assertRaisesRegex(ValueError, "factual"):
            DelayedCredit.review(self.value.state_map.reinterpret(rows), self.value)
        info = rows[1].state.info
        original = info["register_step"]
        info["register_step"] = replace(original, retained=(1,))
        with self.assertRaisesRegex(ValueError, "interrupted"):
            DelayedCredit.review(rows, self.value)
        info["register_step"] = original
        info = rows[-1].state.info
        info["register_read"] = ()
        with self.assertRaisesRegex(ValueError, "actual read"):
            DelayedCredit.review(rows, self.value)
        info["register_read"] = atoms(1)
        info["register_step"] = replace(info["register_step"], version=10)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            DelayedCredit.review(rows, self.value)

    def test_first_fit_and_replay_are_factual_evaluation_is_frozen(self):
        m = self.m
        rows = m.collect_round(128*6)
        encoded = m.fit(rows)
        reg = m.value.state_map
        self.assertEqual(reg.feedback.settled, 0)
        self.assertTrue(reg.delayed.access)
        self.assertEqual(reg.delayed, DelayedCredit.review(encoded, m.value))
        snapshot = pickle.dumps(reg)
        m.evaluate(8)
        self.assertEqual(snapshot, pickle.dumps(reg))
        more = m.collect_round(30)
        encoded = m.fit(rows + more)
        self.assertEqual(reg.feedback.settled, len(more))
        self.assertEqual(reg.delayed, DelayedCredit.review(encoded, m.value))
