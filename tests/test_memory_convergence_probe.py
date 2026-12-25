"""The evaluator may inspect all inputs. The learning actor cannot."""
import pickle
import unittest
from unittest.mock import Mock

from core.arch.sequential_decision import SequentialDecisionPolicy
from probes.memory_convergence_probe import (
    INPUTS, KINDS, SETUPS, episode, evaluate, optimum, trial,
)


class MemoryConvergenceTests(unittest.TestCase):
    def test_optimum_counts_reading_and_answer_costs(self):
        # Inputs are ordered 00, 01, 10, 11. Each truth table is a bit mask.
        for table, expected in ((0, .95), (12, .90), (8, .875), (6, .85)):
            self.assertAlmostEqual(optimum(table, SETUPS["normal"]), expected)
            self.assertAlmostEqual(optimum(15 - table, SETUPS["normal"]), expected)
        for setup in ("short", "masked"):
            self.assertAlmostEqual(optimum(6, SETUPS[setup]), .45)
            self.assertAlmostEqual(optimum(8, SETUPS[setup]), .70)
        self.assertAlmostEqual(optimum(6, SETUPS["expensive"]), .20)

    def test_only_a_selected_read_exposes_the_slot(self):
        for name in ("normal", "masked"):
            setup = SETUPS[name]
            actor = Mock()
            slots = Mock()
            slots.__getitem__ = Mock(return_value=1)

            def choose(observe, execute, **kwargs):
                before, available = observe()
                self.assertEqual(before, (-1, -1))
                self.assertEqual(set(available), set(KINDS))
                slots.__getitem__.assert_not_called()
                execute(Mock(kind="read.1", objects=(1,)))
                after, available = observe()
                self.assertEqual(after, (-1, -1 if setup.hidden else 1))
                self.assertNotIn("read.1", available)
                execute(Mock(kind="answer.0", objects=(0,)))
                self.assertEqual(observe()[1], {})

            actor.run.side_effect = choose
            _, answer = episode(actor, setup, slots)
            self.assertEqual(answer, 0)
            slots.__getitem__.assert_called_once_with(1)

    def test_scoring_the_same_policy_on_other_targets_cannot_change_its_path(self):
        policy = SequentialDecisionPolicy(("a", "b"), KINDS, seed=1)
        for x in INPUTS * 16:
            trace, answer = episode(policy, SETUPS["normal"], x, learn=True)
            policy.settle(trace, float(answer == (x[0] ^ x[1])))
        frozen = pickle.dumps(policy)
        a = evaluate(policy, SETUPS["normal"], 6)
        b = evaluate(policy, SETUPS["normal"], 9)
        self.assertEqual(a["paths"], b["paths"])
        self.assertEqual(pickle.dumps(policy), frozen)

    def test_changing_evaluation_schedule_preserves_training(self):
        before = trial(8, 7201, SETUPS["normal"], (8, 16, 64))
        after = trial(8, 7201, SETUPS["normal"], (64,))
        self.assertEqual(before["records"][64], after["records"][64])

    def test_conditional_and_joint_reads_are_learned_without_step_rewards(self):
        for table, reads in ((8, 1.5), (6, 2.)):
            result = trial(table, 7201, SETUPS["normal"])
            final = result["records"][1024]
            self.assertEqual(final["accuracy"], 1.)
            self.assertEqual(final["reads"], reads)
            self.assertAlmostEqual(final["utility"], result["best"])


if __name__ == "__main__":
    unittest.main()
