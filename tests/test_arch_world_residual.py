"""Short-lived model innovations follow only executed transitions."""
import unittest

import numpy as np

from core.arch import PointMass, State, SystemConfig, build_search_system
from core.arch.reference import ResidualBias, RidgeWorldModel


class WorldResidualTests(unittest.TestCase):
    def test_repeated_error_then_reversal(self):
        bias = ResidualBias(2)
        bias.observe([2., -1.], [0., 0.])
        np.testing.assert_array_equal(bias.offset, [0., 0.])
        bias.observe([2., 1.], [0., 0.])
        np.testing.assert_array_equal(bias.offset, [2., 0.])
        raw = bias.observe([2., 0.], [2., 0.])
        np.testing.assert_array_equal(raw, [2., 0.])
        np.testing.assert_array_equal(bias.offset, [2., 0.])
        bias.observe([-2., 0.], [2., 0.])
        np.testing.assert_array_equal(bias.offset, [0., 0.])

    def test_multiple_predictions_do_not_commit_and_memory_sees_corrected_obs(self):
        model = RidgeWorldModel(2, (0, 1), residual_width=1, obs_dim=1,
                                memory_step_fn=lambda mem, obs: mem + obs)
        model.weights = np.zeros((4, 1))
        bias = model.residual_bias
        bias.offset[0] = 2.
        for _ in range(3):
            pred = model.predict_batch([[1., 4.], [1., 5.]], [0, 1])
            np.testing.assert_array_equal(pred, [[2., 6.], [2., 7.]])
        np.testing.assert_array_equal(bias.previous, [0.])
        np.testing.assert_array_equal(bias.offset, [2.])

    def test_actual_feedback_and_reset_across_episodes_replay_and_eval(self):
        system = build_search_system(PointMass, SystemConfig(max_episode_steps=4),
                                     node_circuit_gpu=False, world_residual=True)
        system.behavior.act = lambda state, history: 1
        model = system.world
        unfitted = system.collect_round(4)
        self.assertNotIn("raw_prediction_error", unfitted[0].info)
        model.fit(system.encode_transitions(unfitted))
        model.weights.fill(0.)
        rows = system.collect_round(8)
        self.assertEqual([r.prediction_error for r in rows], [1., 1., 0., 0.] * 2)
        self.assertEqual([r.info["raw_prediction_error"] for r in rows], [1.] * 8)
        self.assertEqual(model.residual_bias.offset[0], 0.)
        system.encode_transitions(rows)
        self.assertEqual(model.residual_bias.offset[0], 0.)
        model.residual_bias.offset[0] = 42.
        with system.evaluation_mode():
            self.assertEqual(model.residual_bias.offset[0], 0.)
            model.residual_bias.offset[0] = 3.
        self.assertEqual(model.residual_bias.offset[0], 42.)
        model.fit(system.encode_transitions(rows))
        self.assertEqual(model.residual_bias.offset[0], 0.)
