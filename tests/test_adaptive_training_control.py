import json
from types import SimpleNamespace
import unittest

import numpy as np

from probes import adaptive_training_control as probe


class TrainingControlProbeTest(unittest.TestCase):
    def test_cold_start_uses_persistence_and_counts_real_zero(self):
        valid = SimpleNamespace(prediction_error=0., info={"prediction_available": True})
        cold = SimpleNamespace(obs=np.array([1.]), next_obs=np.array([3.]),
                               prediction_error=0., info={"prediction_available": False})
        self.assertEqual(probe._score([cold, valid]), -1.)

    def test_paired_real_fits_and_delayed_feedback(self):
        result = probe.run("Reversal", rounds=10, steps=8)
        self.assertEqual(result["paired_steps"], 80)
        summary = probe.summarize([result])
        self.assertEqual(summary["fresh"]["world_replay"], 0)
        self.assertGreater(summary["replay"]["world_replay"], 0)
        self.assertGreater(summary["adaptive"]["cost"], 0)
        self.assertEqual(summary["no_cost"]["cost"], 0)
        self.assertGreater(summary["no_cost"]["operations"]["call"], 0)
        self.assertEqual(summary, probe.summarize([json.loads(json.dumps(result, allow_nan=False))]))
        rounds = result["arms"]["adaptive"]["rounds"]
        self.assertEqual(rounds[0]["predicted"], 0)
        self.assertEqual([r["reverse"] for r in rounds],
                         [False, False, True, True, False, False, True, True, False, False])
        for i, r in enumerate(rounds):
            for batch in r["world"] + r["value"]:
                self.assertLessEqual(max(batch), i)
            d = r["decision"]
            self.assertEqual(sum(d["targets"].values()), r["training_rows"])
            self.assertEqual(d["utility"], -rounds[i+1]["loss"] if i+1 < len(rounds) else None)

    def test_changing_validation_world_leaves_training_unchanged(self):
        args = ("MountainCar", "adaptive", 101, 5, 8)
        self.assertEqual(probe._arm(*args, validation_base=8_000_000),
                         probe._arm(*args, validation_base=9_000_000))
        with self.assertRaises(ValueError):
            probe.run("Reversal", seed=101, rounds=10, steps=8, validation_base=102)


if __name__ == "__main__":
    unittest.main()
