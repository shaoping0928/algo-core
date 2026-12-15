import pickle
import unittest
from dataclasses import replace

from core.arch import RegisterConfig, Signal, StateTransition, SystemConfig
from core.arch.decision_registers import DecisionRegisters
from core.arch.factory import build_reference_q_system
from core.arch.register_feedback import DelayedCredit
from core.arch.toy import MultiCueWalk
from tests.test_decision_registers import build, state
from tests.test_register_delayed import atoms, episode


def config(**changes):
    return RegisterConfig(second="adaptive", feedback="history", reinterpret=True, **changes)


class CombinedRegisterTests(unittest.TestCase):
    def test_trials_are_optional_and_check_operation_budget(self):
        self.assertFalse(RegisterConfig().accumulate or RegisterConfig().explore_pairs)
        for change in (dict(slots=1), dict(slots=3), dict(budget=1), dict(second="always"),
                       dict(placement="fifo"), dict(feedback="observe")):
            with self.assertRaises(ValueError):
                replace(config(explore_pairs=True), **change)

    def test_reduction_overwrites_read_operand_and_reuses_its_value(self):
        reg = DecisionRegisters(config(accumulate=True), [(0, 0)])
        session = reg.episode(1)
        steps = [session.decide(state(x))[1] for x in (1., 3., 2., 4., 5.)]
        # The first two entries are ordinary observations. A sum numerically
        # equal to the second observation must remain distinguishable.
        self.assertNotEqual(steps[2].payload, steps[1].payload)
        for i, expected in enumerate((3., 7., 12.), 2):
            e = steps[i]
            self.assertEqual((e.evicted, e.operations), (e.source, 2))
            self.assertEqual(e.source, i-1 if i > 2 else 0)
            self.assertEqual(e.read, steps[e.source].payload)
            self.assertEqual(reg._vector(e.payload).tolist(), [1., expected, 1.])
            self.assertEqual(set(e.retained), {1, i})
        self.assertFalse(reg.reduce(atoms(1), ((0, 1, 2.),)))
        self.assertFalse(reg.reduce(atoms(1e308), atoms(1e308)))

    def test_common_observations_use_only_closed_training_episodes(self):
        reg = DecisionRegisters(config(accumulate=True), [(0, 0)])
        s = reg.episode(0)
        reg.observe_episode([s.decide(state(i))[1] for i in (1, 2, 3, 3)])
        self.assertFalse(reg.varying(atoms(1)))
        s = reg.episode(1)
        reg.observe_episode([s.decide(state(i))[1] for i in (3, 4)])
        self.assertEqual(reg.common, {atoms(3)})
        session = reg.episode(2)
        steps = [session.decide(state(i))[1] for i in (1, 2, 3, 4)]
        self.assertFalse(steps[2].written)
        self.assertTrue(steps[3].derived)
        self.assertEqual(reg.common, {atoms(3)})

    def test_conditional_evidence_promotes_real_double_reads_in_both_orders(self):
        m = build(config(explore_pairs=True))
        reg = m.value.state_map
        rows = []
        for i in range(64):
            x, p = i % 2, (i//2) % 2
            rows.extend(episode(i, x, x ^ p, both=True, peer=10+p))
        credit = DelayedCredit.review(rows, m.value, conditioning="history", explore_pairs=True)
        self.assertTrue(credit.potential)
        reg.delayed = credit
        # Isolate the evidence for the pair from the single-read estimates.
        reg.delayed.access.clear()
        for pair in ((1, 10), (10, 1)):
            s = reg.episode(1)
            for symbol in (*pair, 42):
                _, e = s.decide(state(symbol))
            self.assertEqual({e.source, e.second_source}, {0, 1})
            self.assertGreater(e.pair_effect, reg.config.min_effect)
            self.assertEqual(e.operations, 2)
        single = sum((episode(i, i%2, i%2) for i in range(16)), [])
        credit = DelayedCredit.review(single, m.value, conditioning="history", explore_pairs=True)
        self.assertFalse(credit.pair_access or credit.potential)

    def test_derived_credit_and_invalid_payload(self):
        m = build(config(accumulate=True))
        reg = DecisionRegisters(config(accumulate=True), [(0, 0)])
        reg.common = {atoms(42)}
        reg.queries.add(atoms(42))
        m.value.state_map = reg
        rows = []
        for i in range(20):
            s = reg.episode(i)
            for t, x in enumerate((i%2, 5, 2, 3, 42)):
                if t == 4:
                    reg.relevance[atoms(42), e.payload[0]] = 1.
                a, e = s.decide(state(x))
                a.info["register_step"] = e
                rows.append(StateTransition(a, 0, a, Signal(dopamine=float(t==4 and i%2),
                                                            done=t==4), i, t))
        result = DelayedCredit.review(rows, m.value, conditioning="history")
        self.assertIn(rows[-2].state.info["register_step"].payload, result.writes)
        info = rows[-2].state.info
        info["register_step"] = replace(info["register_step"], derived=atoms(99))
        with self.assertRaisesRegex(ValueError, "reduction"):
            DelayedCredit.review(rows, m.value, conditioning="history")

    def test_online_fit_then_frozen_evaluation(self):
        m = build_reference_q_system(lambda seed: MultiCueWalk(seed, cues=5),
                                     SystemConfig(seed=7, epsilon=1., max_episode_steps=6),
                                     registers=config(accumulate=True, explore_pairs=True))
        raw = m.collect_round(96*6)
        m.fit(raw)
        reg = m.value.state_map
        self.assertTrue(any(r.info["register_step"].derived for r in raw))
        next_rows = m.collect_round(12*6)
        m.fit(raw + next_rows)
        snapshot = pickle.dumps(reg)
        trace = []
        m.evaluate(12, register_trace=trace.append)
        self.assertTrue(all(e.operations <= 2 and len(e.retained) <= 2 for e in trace))
        self.assertEqual(snapshot, pickle.dumps(reg))
