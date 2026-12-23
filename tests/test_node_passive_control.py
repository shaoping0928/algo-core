"""Checks for paired controls, independent of the cost of a full training run."""
import unittest
from unittest.mock import patch

from probes import node_passive_control as probe


class PassiveControlTests(unittest.TestCase):
    def test_pairing_rejects_different_forecasts_even_if_losses_match(self):
        called = []

        def train(task, seed, name):
            called.append(name)
            values = [1., -1.] if name == "inputs" else [-1., 1.]
            return dict(deployed_forecasts=values, world_mse=1.), {}

        with patch.object(probe, "train", train):
            with self.assertRaisesRegex(AssertionError, "deployed_forecasts"):
                probe.paired(("example", 0, 2))
        self.assertEqual(called, ["spread", "both", "counts", "inputs"])

    def test_per_frame_losses_and_per_seed_direction(self):
        def arm(n, mse, ops, cue=None):
            data = dict.fromkeys(probe.COUNTERS, 0)
            data.update(predictions=n, baseline_mse=1., mse=mse, operations=ops,
                        cpu_seconds=1., wall_seconds=2., active={1: dict(cue=cue)})
            return data

        runs = []
        for n, loss, count in [(1, .25, 0), (3, .75, 1)]:
            arms = {key: arm(n, .5, n) for key in probe.ARMS}
            arms["both"] = arm(n, loss, count, "activity" if n == 3 else None)
            runs.append(dict(arms=arms))
        result = probe.summary(runs)["both"]
        self.assertEqual(result["mse"], .625)
        self.assertEqual(result["mse_gain"], -.125)
        self.assertEqual(result["operations_saved"], 3)
        self.assertEqual(result["operations_per_frame"], .25)
        self.assertEqual(result["with_cue"], 1)
        self.assertEqual((result["improved_seeds"], result["worsened_seeds"]), (1, 1))
