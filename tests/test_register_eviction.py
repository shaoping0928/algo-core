import pickle
import unittest
from dataclasses import replace

from core.arch import RegisterConfig
from core.arch.decision_registers import DecisionRegisters
from core.arch.register_feedback import ReadGain
from core.arch.register_redundancy import matched_redundancy
from tests.test_decision_registers import state
from tests.test_register_delayed import atoms, episode


def model(**kwargs):
    cfg = RegisterConfig(feedback="history", eviction_min_episodes=4, **kwargs)
    return DecisionRegisters(cfg, [(0, 0)])


def history():
    return [row for i in range(4) for row in episode(i, i, i % 2, peer=10)]


def play(reg, *xs, seed=None):
    session = reg.episode(50, seed=seed)
    return [session.decide(state(x))[1] for x in xs]


class RegisterEvictionTests(unittest.TestCase):
    @staticmethod
    def comparisons(outcome=lambda x, y: y, action=lambda x, y: 0):
        return [r for x in range(2) for y in range(2)
                for r in episode(2*x+y, x, outcome(x, y), peer=10+y, action=action(x, y))]

    def test_match_varying_content_only_with_contrasting_outcomes_elsewhere(self):
        rows = self.comparisons()
        expected = matched_redundancy(rows, 2, set(), 4)
        self.assertEqual(set(expected), {0})
        self.assertEqual(expected[0].contexts, 2)
        self.assertEqual(expected[0].variants, {atoms(0), atoms(1)})
        self.assertFalse(expected[0].protected)
        self.assertEqual(matched_redundancy(rows[::-1]+rows, 2, set(), 4), expected)
        self.assertFalse(matched_redundancy(rows*2, 2, set(), 5))
        self.assertFalse(matched_redundancy(rows*2, 3, set(), 4))
        self.assertFalse(matched_redundancy(rows[:-1], 2, set(), 4))
        self.assertFalse(matched_redundancy(self.comparisons(lambda x, y: 1), 2, set(), 4))

    def test_match_preserves_joint_rules_and_abstains_on_missing_or_noisy_data(self):
        for outcome in (lambda x, y: x ^ y, lambda x, y: x & y):
            self.assertFalse(matched_redundancy(self.comparisons(outcome), 2, set(), 4))
        rows = self.comparisons(action=lambda x, y: x)
        self.assertFalse(matched_redundancy(rows, 2, set(), 4))
        rows = self.comparisons() + episode(8, 0, 1, peer=10)
        self.assertFalse(matched_redundancy(rows, 2, set(), 4))

    def test_match_protects_whole_group_and_keeps_unseen_variant(self):
        for bad in (True, -1, 1, 2.5):
            with self.assertRaises(ValueError):
                model(eviction_min_contexts=bad)
        with self.assertRaises(ValueError):
            RegisterConfig(feedback="history", eviction_min_contexts=2)
        reg = model(eviction_min_contexts=2)
        rows = self.comparisons()
        reg.matched_evidence = matched_redundancy(rows, 2, {atoms(1)}, 4)
        self.assertFalse(reg.redundant(0, atoms(0)))
        reg.matched_evidence = matched_redundancy(rows, 2, set(), 4)
        self.assertFalse(reg.redundant(0, atoms(2)))
        self.assertFalse(reg.redundant(1, atoms(1)))
        reg.retention[atoms(0)[0]] = 10.
        event = play(reg, 0, 10, 43)[-1]
        self.assertTrue(event.evicted_redundant)
        self.assertEqual(event.evicted, 0)
        reg.config = replace(reg.config, eviction_min_contexts=0)
        self.assertFalse(play(reg, 0, 10, 43)[-1].written)

    def test_config_and_training_support(self):
        self.assertEqual(RegisterConfig().eviction_min_episodes, 0)
        for n in (-1, 1, True, 2.5):
            with self.assertRaises(ValueError):
                RegisterConfig(feedback="history", eviction_min_episodes=n)
        with self.assertRaises(ValueError):
            RegisterConfig(eviction_min_episodes=4)
        reg = model()
        rows = history()
        self.assertFalse(reg._find_redundant(rows[:-1] * 3))
        self.assertFalse(reg._find_redundant(
            [r for i in range(4) for r in episode(i, 1, i % 2)]))
        fixed = {1: atoms(10), 2: atoms(43), 3: atoms(42)}
        self.assertEqual(reg._find_redundant(rows[::-1] + rows), fixed)
        self.assertNotIn(1, reg._find_redundant(rows + episode(4, 10, 0, peer=11)))
        self.assertNotIn(3, reg._find_redundant(rows + episode(4, 4, 0, twice=True)))
        self.assertNotIn(1, reg._find_redundant(rows + episode(4, 5, 0, peer=9)))

    def test_positive_delayed_or_pair_use_protects_binding(self):
        reg = model()
        stat = ReadGain()
        stat.add(.1)
        stat.add(.1)
        reg.delayed.storage[atoms(42), atoms(10)] = stat
        reg.delayed.potential[atoms(43)] = .1
        self.assertEqual(reg._find_redundant(history()), {3: atoms(42)})

    def test_constant_can_still_query_but_cannot_replace_useful_history(self):
        reg = model()
        reg.redundant_at = reg._find_redundant(history())
        reg.retention[atoms(43)[0]] = 10.
        reg.queries.add(atoms(43))
        reg.relevance[atoms(43), atoms(3)[0]] = .5
        saved = pickle.dumps(reg)
        e = play(reg, 3, 9, 43)[-1]
        self.assertTrue(e.redundant_input)
        self.assertEqual(e.read, atoms(3))
        self.assertFalse(e.written)
        self.assertEqual(e.retained, (0, 1))
        self.assertEqual(pickle.dumps(reg), saved)
        # The same observation arriving out of schedule remains eligible.
        self.assertTrue(play(reg, 3, 9, 0, 43)[-1].written)
        reg.config = replace(reg.config, eviction_min_episodes=0)
        self.assertTrue(play(reg, 3, 9, 43)[-1].written)

    def test_evict_only_under_pressure_without_irreversible_deletion(self):
        reg = model(second="adaptive")
        reg.redundant_at = reg._find_redundant(history())
        reg.retention[atoms(10)[0]] = 10.
        a, b, c = play(reg, 2, 10, 77)
        self.assertTrue(b.written)
        self.assertEqual(b.payload, atoms(10))
        self.assertTrue(c.evicted_redundant)
        self.assertEqual(c.evicted, 1)
        self.assertEqual(c.retained, (0, 2))
        self.assertEqual(c.operations, 1)
        self.assertFalse(c.derived)
        self.assertEqual(b.payload, atoms(10))
        self.assertEqual(a.payload, atoms(2))

    def test_reclamation_does_not_interrupt_an_in_place_reduction(self):
        reg = model(accumulate=True, second="adaptive")
        reg.redundant_at = reg._find_redundant(history())
        _, _, c, d = play(reg, 2, 10, 77, 78)
        self.assertEqual(c.source, 0)
        self.assertEqual(d.source, 2)
        self.assertTrue(c.derived and d.derived)
        self.assertEqual(d.retained, (3, 1))
        self.assertFalse(c.evicted_redundant or d.evicted_redundant)
        self.assertEqual(d.operations, 2)

    def test_exploration_is_not_filtered(self):
        reg = model()
        reg.redundant_at = reg._find_redundant(history())
        trials = [play(reg, 2, 10, 43, seed=i)[-1] for i in range(32)]
        self.assertTrue(all(e.exploring and not e.redundant_input for e in trials))
        self.assertTrue(any(e.written for e in trials))
