import unittest

import numpy as np

from multiscale_stage_model import StageEncoder, stage_descriptors
from stage_exit_kernel import CENSORED, EXIT, TERMINAL, StageExitEstimate
from stage_summary import StageSummarizer, StageSummaryExitReadout


class StageSummaryTests(unittest.TestCase):
    def test_live_origin_matches_batch_summary_without_future_observations(self):
        observations = np.random.default_rng(31).normal(size=(4, 48, 2)).astype(np.float32)
        _, _, descriptors = stage_descriptors(observations, window=8, recent=2, stride=2)
        encoder = StageEncoder().fit(descriptors.reshape(-1, 4), 3)
        summarizer = StageSummarizer(encoder, window=8, recent=2, stride=2, older_window=7,
                                     n_older=3).fit_older(observations)
        batched = summarizer.summarize(observations)
        expected = batched.keys(3, 3)[0]
        for index, end in enumerate(batched.ends):
            with self.subTest(end=end):
                live = summarizer.latest(observations[0, :end + 1])
                np.testing.assert_array_equal(live.keys(3, 3)[0, -1], expected[index])
        initial = summarizer.latest(observations[0, :8])
        self.assertEqual(int(initial.age[0, -1]), -1)
        self.assertEqual(int(initial.older[0, -1]), -1)

    def test_readout_preserves_unknown_and_requires_separate_action_evidence(self):
        keys = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]])
        readout = StageSummaryExitReadout(2, (2, 4)).fit(
            keys, np.array([1, -1, -1]), np.array([1, 2, 3]), np.array([EXIT, CENSORED, TERMINAL]),
        )
        np.testing.assert_array_equal(
            readout.outcome(np.array([1, -1, -1]), np.array([1, 2, 3]),
                            np.array([EXIT, CENSORED, TERMINAL]), 2),
            [1, readout.stay, readout.stay],
        )
        prior = readout.probabilities(keys, 4, fields=(1,))[1]
        self.assertGreater(prior[readout.unknown], 0.0)
        unseen = readout.probabilities(np.array([[5, 5, 5, 5]]), 4)[0]
        self.assertEqual(unseen[readout.unknown], 1.0)
        self.assertIsNone(readout.with_action(StageExitEstimate({}, 0.0, 1.0, 0), prior))
        combined = readout.with_action(StageExitEstimate({1: 0.5}, 0.0, 0.5, 32), prior)
        self.assertAlmostEqual(combined[readout.unknown], 0.25 + 0.5 * prior[readout.unknown])
        self.assertAlmostEqual(combined.sum(), 1.0)
