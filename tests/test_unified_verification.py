"""Sampling and coverage contracts for the unified verification probe."""

from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import unified_base_verification_probe as probe


class TestUnifiedVerification(unittest.TestCase):
    def test_logic_disjoint_seeds_and_all_inputs(self):
        inputs = []

        class FixedActionSystem:
            def __init__(self, env_factory, cfg, **kwargs):
                self.env_factory = env_factory
                self._episode_counter = cfg.rounds * cfg.steps_per_round
                self.world = SimpleNamespace(_outcome_kb=None)

            def run(self):
                pass

            def evaluate(self, worlds, seed_base, details=False):
                returns = []
                for i in range(worlds):
                    env = self.env_factory(seed_base + i)
                    obs = env.reset()
                    if details:
                        inputs.append(tuple(obs[:3]))
                    _, signal, _ = env.step(0)
                    returns.append(signal.dopamine)
                return dict(world_returns=returns, mean_return=np.mean(returns))

        with patch.object(probe, "build_search_system", FixedActionSystem), patch("builtins.print"):
            res = probe._run_world_logic()
        self.assertLessEqual(res["train_seeds_half_open"][1], res["eval_seeds_half_open"][0])
        self.assertEqual(inputs, list(product(range(4), range(2), range(2))) * 2)
        for name in ("linear", "outcome_rule_kb"):
            self.assertEqual(res["truth_table"][name]["hits"], 4)
            self.assertEqual(len(res["truth_table"][name]["missed_inputs"]), 12)

    def test_fixed_cases_once_and_restore_training_factory(self):
        old = object()
        system = SimpleNamespace(env_factory=old)
        cases = [(np.array([n]), n % 4) for n in range(1, 18)]
        seen = []

        def evaluate(worlds, seed_base, details):
            hits = []
            for i in range(worlds):
                env = system.env_factory(seed_base + i)
                seen.append(int(env.reset()[-2] * 32))
                hits.append(env.step(0)[1])
            return {"world_returns": hits}

        def make_world(sample, seed):
            return probe.RealChineseIntentWorld([sample], 32, seed=seed, cap=1)

        system.evaluate = evaluate
        hits = probe._evaluate_cases(system, cases, make_world, seed_base=8000)
        self.assertEqual(seen, list(range(1, 18)))
        self.assertEqual(sum(hits), 4)
        self.assertIs(system.env_factory, old)
        with self.assertRaises(ValueError):
            probe._evaluate_cases(system, [], make_world, seed_base=8000)
        with patch.object(system, "evaluate", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                probe._evaluate_cases(system, cases, make_world, seed_base=8000)
        self.assertIs(system.env_factory, old)
