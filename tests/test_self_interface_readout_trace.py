"""The readout diagnostic may observe training but cannot consume training draws."""
import unittest

import numpy as np

from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import TASKS
from probes.self_interface_readout_trace import _ReadoutTrace, _tie_counts


class ReadoutTraceTests(unittest.TestCase):
    def test_forks_do_not_change_actions_or_learned_state(self):
        spec = TASKS["flappy"]
        runtime = SelfInterfaceRuntime(forecast_choice=True)
        trace = _ReadoutTrace("flappy", 0, runtime)
        baseline = OnlineSelfController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                                        seed=0, update_mode="online")
        kwargs = dict(seed=0, total_frames=460, max_episode_steps=spec["cap"])
        baseline.train(spec["factory"](0), runtime=SelfInterfaceRuntime(forecast_choice=True),
                       **kwargs)
        trace.train(trace.env, runtime=runtime, **kwargs)
        self.assertGreater(trace.compared, 0)
        self.assertTrue(trace.divergences)
        fork = trace.divergences[0]
        self.assertIn("policy.use_linear", fork["authorized_by"])
        mae = fork["outcomes"]["linear"]["mae"]
        gain = mae["full"] - mae["linear"]
        rate = runtime.interface.residuals.ema_rate
        self.assertAlmostEqual(fork["settled_gain"], (1 - rate) * fork["previous_gain"] + rate * gain)
        self.assertEqual([r.action for r in trace.replay], [r.action for r in baseline.replay])
        np.testing.assert_array_equal(trace.rng.rand(10), baseline.rng.rand(10))
        np.testing.assert_array_equal(trace.model.rng.rand(10), baseline.model.rng.rand(10))
        np.testing.assert_array_equal(trace.model.buffer_y, baseline.model.buffer_y)
        np.testing.assert_array_equal(
            trace.model.predict(trace.model.buffer_x[:100]),
            baseline.model.predict(baseline.model.buffer_x[:100]),
        )
        self.assertEqual(trace.linear_dynamics, baseline.linear_dynamics)

    def test_ties_count_distinct_branches_brought_to_zero(self):
        def event(raw, costs):
            return {"plans": {"full": {"branches": [
                dict(raw_best_risk=x, best_risk=y) for x, y in zip(raw, costs)
            ]}}}

        events = [event([-.1, -.2], [0, 0]), event([0, 0], [0, 0]), event([1, 2], [1, 2])]
        self.assertEqual(_tie_counts(events, "full"),
                         dict(raw=1, clipped=2, clipped_zero=2, distinct_to_zero=1))
