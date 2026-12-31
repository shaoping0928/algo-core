"""Training probes must leave exploratory actions and subsequent decisions alone."""
import unittest

import numpy as np

from probes.self_interface_training_fork import PLANNERS, _TrainingFork, _validate


class TrainingForkTests(unittest.TestCase):
    def test_only_the_first_greedy_disagreement_is_flipped(self):
        arms = []
        for name in PLANNERS:
            for flip in (False, True):
                c = _TrainingFork(name, flip, action_space=(0, 1), obs_dim=1,
                                  max_plan_sequences=2, seed=13)
                c.model.updates = c.model.min_updates

                # Make the two policies deterministically disagree.
                def costs(features, *, head, with_hazard=False):
                    risk = features[:, 1 if c.contract == "original" else 2]
                    if c.tracing:
                        c.trace.append((features.copy(), features[:, :1].copy(), risk.copy()))
                    return features[:, :1], risk

                c._transition_batch = costs
                obs = np.zeros(1)
                reference = np.random.RandomState(13)
                reference.rand()
                expected_random = int(reference.randint(2))
                self.assertEqual(c.choose_action(obs, epsilon=1.), expected_random)
                self.assertIsNone(c.fork)
                c.observe_step(obs, expected_random, obs, pain=0., dopamine=0., step=0)
                own_action = int(name == "original")
                selected = c.choose_action(obs, epsilon=0.)
                self.assertEqual(selected, 1 - own_action if flip else own_action)
                c.observe_step(obs, selected, obs, pain=0., dopamine=0., step=1)
                self.assertEqual(c.choose_action(obs, epsilon=0.), own_action)
                c.end_episode()
                reference.rand(2)
                self.assertEqual(c.rng.rand(), reference.rand())
                self.assertEqual(c.fork["enqueue_frame"], 1)
                arms.append((dict(fork=c.fork, trained=name, flip=flip), np.asarray(c.prefix)))
        _validate(arms)


if __name__ == "__main__":
    unittest.main()
