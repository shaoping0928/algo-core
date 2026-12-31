"""Check that each branch starts at the factual fork, with its own environment."""
import unittest

import numpy as np

from probes.self_interface_planning_trace import _ProbeController, _world, summarize


class _Clock:
    def reset(self):
        self.t = 10
        return np.array([self.t])

    def step(self, action):
        self.t += 1 + action
        return np.array([self.t]), 0., self.t >= 14

    def feedback(self):
        return dict(pain=float(self.t >= 14))


class PlanningTraceTests(unittest.TestCase):
    def setUp(self):
        self.env = _Clock()
        self.spec = dict(factory=lambda seed: self.env, cap=5)
        self.c = _ProbeController(action_space=(0, 1), obs_dim=1, update_mode="online",
                                  max_plan_sequences=4)
        self.c.model.updates = self.c.model.min_updates
        self.c._step_extent[:] = 2.
        # Perfect dynamics, but visiting t=12 is assigned a high cost. The old
        # planner projects both possible successors back to 10 on every step.
        self.c.model.predict = lambda x: np.column_stack((1 + x[:, 2], x[:, 0] == 12))

    def test_only_risk_input_changes_and_branches_keep_the_prefix(self):
        w = _world(self.c, self.spec, 0)
        self.assertEqual(w["frame"], 1)
        self.assertEqual(self.env.t, 11)
        self.assertEqual(w["plans"]["original"]["action"], 0)
        self.assertEqual(w["plans"]["shared"]["action"], 1)
        self.assertEqual(w["sensitivity"][0]["into_original"]["action"], 1)
        self.assertEqual(w["sensitivity"][0]["into_shared"]["action"], 0)
        self.assertEqual(w["exact"]["frozen_hazard"]["action"], 1)
        self.assertEqual(w["exact"]["observed_pain"]["action"], 0)
        for tail in w["follow"].values():
            self.assertEqual(tail["original"]["steps"], 4)
            self.assertEqual(tail["shared"]["steps"], 3)
        self.assertFalse(self.c.replay)

    def test_insufficient_horizon_does_not_get_an_exact_score(self):
        w = _world(self.c, dict(self.spec, cap=2), 0)
        self.assertEqual(w["frame"], 1)
        self.assertIsNone(w["exact"])

    def test_identical_plans_are_kept_in_policy_scores(self):
        w = _world(self.c, dict(self.spec, cap=1), 0)
        self.assertIsNone(w["frame"])
        result, = summarize([dict(task="cartpole", trained="shared", worlds=[w],
                                  training=dict(step_bounds=[2.]))])
        self.assertEqual(result["forks"], 0)
        self.assertEqual(result["follow"]["shared"]["policy_score"], 1.)


if __name__ == "__main__":
    unittest.main()
