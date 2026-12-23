"""Independent, paired one-step evaluation of unissued operator candidates."""
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import TransitionOperatorConfig, WindowMemory
from core.arch.types import Signal
from probes.operator_shadow_holdout import evaluate_holdout
from tests.test_rule_trajectory import active
from tests.test_world_rules import ProductWorld, system_for


class VariableWorld(ProductWorld):
    def __init__(self, seed):
        self.stop = 8 if seed % 2 else 4
        self.sign = -1. if seed % 2 else 1.

    def reset(self):
        self.steps = 0
        return np.array([self.sign, 0.])

    def step(self, action):
        self.steps += 1
        # Explicit done is normalized by the evaluator before shadow observation.
        return np.array([self.sign, self.sign * action]), Signal(), self.steps == self.stop


def fitted(env=ProductWorld):
    system = system_for(env, memory=WindowMemory(2, 2), drop_terminal=True,
                        world_rule_operators=TransitionOperatorConfig())
    system.fit(system.collect_round(48))
    return system


class OperatorShadowHoldoutTests(unittest.TestCase):
    def test_shared_real_actions_active_pool_and_unresolved_fallback(self):
        system = fitted()
        # Current and previous observations occupy x0..x3 before the action.
        exact = ("mul", "x0", "x4")
        shifted = ("add", exact, 1.)
        missing = ("div", "x0", 0.)
        active(system.world, 1, ("sub", exact, 2.))
        self.assertFalse(system.world.rule_bank.control.allowed())
        trials = [dict(target=1, term=exact, selected=(shifted, missing),
                       issuance_terms=(missing, shifted), operators=[dict(source_term=exact)]),
                  dict(target=1, term=missing, selected=(exact, shifted))]

        def snapshot():
            return pickle.dumps((system.world, system.memory, system._review_worlds,
                                 system.experience_tree, system._episode_counter))

        before = snapshot()
        cls = type(system)
        with patch.object(cls, "evaluate", autospec=True, side_effect=cls.evaluate) as tracker:
            first, second = evaluate_holdout(system, trials, worlds=2, base=900100)
        self.assertEqual(tracker.call_count, 1)
        self.assertEqual(before, snapshot())
        json.dumps([first, second], allow_nan=False)
        self.assertEqual(first["samples"], 28)  # One warmup and one terminal per episode.
        self.assertEqual(first["candidate_mse"], 0.)
        self.assertEqual(first["active_mse"], 4.)
        self.assertEqual(first["issuance_mse"], 1.)
        self.assertEqual(first["source_mse"], [0.])
        self.assertEqual(first["selected_mse"], [1., first["baseline_mse"]])
        self.assertEqual(first["tail_unresolved"], 28)
        self.assertEqual(first["tail_changed"], 0)
        self.assertEqual(second["candidate_mse"], first["baseline_mse"])
        self.assertEqual(second["candidate_unresolved"], 28)
        self.assertEqual(second["tail_mse"], 1.)
        self.assertEqual(second["selected_mse"], [0., 1.])

    def test_episode_metrics_are_sample_weighted_and_count_changes(self):
        system = fitted(VariableWorld)
        exact = ("mul", "x2", "x4")
        guard = ("le", "x0", 0.)
        trial = dict(target=1, term=("select", guard, ("add", exact, 1.), exact),
                     selected=(("select", guard, ("add", "baseline", 1.), "baseline"),))
        result, = evaluate_holdout(system, [trial], worlds=2, base=900110)
        self.assertEqual([(e["seed"], e["samples"], e["candidate_mse"], e["tail_changed"])
                          for e in result["episodes"]], [(900110, 2, 0., 0), (900111, 6, 1., 6)])
        self.assertEqual(result["candidate_mse"], .75)
        self.assertEqual(result["selected_changed"], [6])
        self.assertEqual(result["active_mse"], result["baseline_mse"])

    def test_skip_no_candidates_and_reject_training_worlds_or_pending_forecasts(self):
        system = fitted()
        self.assertEqual(evaluate_holdout(system, [], worlds=3, base=900120), [])
        trials = [dict(target=0, term=("copy", "x0"), selected=(("copy", "x1"),))]
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_holdout(system, trials, worlds=1, base=system.config.seed)
        bank = system.world.rule_bank
        bank.apply(np.ones((1, 4)), [0], np.zeros((1, 2)), learn=True)
        with self.assertRaisesRegex(ValueError, "settled"):
            evaluate_holdout(system, trials, worlds=1, base=900120)
        self.assertIsNotNone(bank.baseline)
        bank.cancel()
