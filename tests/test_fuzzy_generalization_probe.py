import unittest

from probes.fuzzy_generalization_probe import (
    loss_scale_attempt,
    missing_and_noisy_channels_attempt,
    negative_transfer_attempt,
    tags_attempt,
    transfer_attempt,
    version_isolation_attempt,
)


class FuzzyGeneralizationProbeTests(unittest.TestCase):
    def test_transfer_and_version_boundaries(self):
        transfer = transfer_attempt([0])
        self.assertEqual(transfer["mean_frozen_accuracy"], 1.0)
        self.assertEqual(transfer["mean_cold_accuracy"], 0.0)
        self.assertTrue(transfer["frozen_eval_does_not_update_table"])
        version = version_isolation_attempt()
        self.assertEqual(version["same_version_accuracy"], 1.0)
        self.assertEqual(version["new_version_accuracy"], 0.0)

    def test_negative_transfer_and_other_generalization_attempts(self):
        negative = negative_transfer_attempt()
        self.assertEqual(negative["reversed_cold_frozen_accuracy"], 0.0)
        self.assertEqual(negative["reversed_after_frozen_accuracy"], 1.0)
        self.assertEqual(negative["reversed_online_first_hit"], 4)
        self.assertEqual(tags_attempt([0, 1])["accuracy"], 1.0)
        channels = missing_and_noisy_channels_attempt()
        self.assertEqual(channels["missing_channels_prediction"], "full")
        self.assertEqual(channels["noisy_channel_hits"], 0)
        scales = loss_scale_attempt()
        self.assertTrue(scales["1.0"]["correct"])
        self.assertTrue(scales["100.0"]["correct"])


if __name__ == "__main__":
    unittest.main()
