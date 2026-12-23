"""The first choice and its continuation must learn from the same context."""
import unittest

from probes import node_passive_probe as probe


class PassiveDecisionTests(unittest.TestCase):
    def test_blank_prefix_and_query_have_different_values_before_any_read(self):
        trial = probe.run(201, "padded", "both")
        stats = trial["stats"]
        self.assertEqual(stats["missed_correction"], 0)
        self.assertEqual(stats["ordinary_operations"], 0)
        self.assertEqual(stats["reset_operations"], 0)
        self.assertEqual(stats["empty_reads"], 0)
        ordinary = trial["examples"]["ordinary"]
        needed = trial["examples"]["needed"]
        self.assertEqual(ordinary["prefix"][-1], needed["prefix"][-1])
        self.assertEqual(ordinary["steps"][0]["action"], "stop")
        self.assertLess(ordinary["steps"][0]["options"]["change"][0], 0.)
        self.assertGreater(needed["steps"][0]["options"]["change"][0], 0.)
        self.assertEqual(len(needed["steps"]), 4)
        self.assertEqual(len({s["readings"][4] for s in needed["steps"]}), 1)

    def test_equal_excitation_can_reverse_the_first_choice_after_retraining(self):
        trials = [probe.run(201, world, "both") for world in ("neighbors", "reversed")]
        self.assertEqual(trials[0]["expression"], trials[1]["expression"])
        for i, trial in enumerate(trials):
            stats = trial["stats"]
            self.assertEqual(stats["missed_first"], 0)
            self.assertEqual(stats["unnecessary_first"], 0)
            self.assertEqual(stats["operations"], 3*stats["needed"])
            first = trial["examples"]["needed"]["steps"][0]
            other = trial["examples"]["unneeded"]["steps"][0]
            self.assertEqual(first["inputs"]["clock"], 0.)
            self.assertNotIn("value", first["inputs"])
            self.assertAlmostEqual(first["inputs"]["entry.2.excite"],
                                   other["inputs"]["entry.2.excite"])
            self.assertEqual(first["inputs"]["entry.2.competition"] >
                             other["inputs"]["entry.2.competition"], bool(i))
