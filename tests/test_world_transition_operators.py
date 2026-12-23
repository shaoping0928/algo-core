"""Integration of learned transition operators in the reviewed world model."""
import pickle
import unittest

import numpy as np

from core.arch import build_search_system
from core.arch.transition_operators import TransitionOperatorConfig
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rules import ProductWorld, system_for


class WorldTransitionOperatorTests(unittest.TestCase):
    def test_opt_in_requires_search_and_control_review(self):
        config = TransitionOperatorConfig()
        with self.assertRaisesRegex(ValueError, "residual_rules"):
            build_search_system(ProductWorld, world_rule_operators=config)
        with self.assertRaisesRegex(ValueError, "TransitionOperatorConfig"):
            system_for(world_rule_operators=True)
        legacy = system_for().world.rule_bank
        self.assertIsNone(legacy.control)
        self.assertTrue(all(m.operator_bank is None for m in legacy.learners))
        bank = system_for(world_rule_operators=config).world.rule_bank
        self.assertFalse(bank.control.allowed())
        left, right = bank.learners
        self.assertIsNotNone(left.operator_bank)
        self.assertIsNotNone(right.operator_bank)
        self.assertIsNot(left.operator_bank, right.operator_bank)

    def test_refit_rejects_pending_forecast_before_world_weights_change(self):
        system = system_for(world_rule_operators=TransitionOperatorConfig())
        rows = system.encode_transitions(system.collect_round(48))
        system.world.fit(rows)
        bank = system.world.rule_bank
        bank.apply(np.ones((1, 2)), [1], np.zeros((1, 2)), learn=True)
        before = pickle.dumps(system.world)
        with self.assertRaisesRegex(RuntimeError, "settle or cancel"):
            system.world.fit(rows)
        self.assertEqual(before, pickle.dumps(system.world))
        bank.cancel()
        system.world.fit(rows)

    def test_factual_support_and_credit_do_not_cross_background_versions(self):
        config = TransitionOperatorConfig(min_uses=16)
        bank = WorldRuleBank(2, operator_config=config)
        rng = np.random.default_rng(201)
        left, right = bank.learners
        selected = 0
        for i, row in enumerate(rng.uniform(.5, 1.5, (192, 3))):
            forecast = np.zeros((1, 2))
            bank.apply(row[None], [i % 2], forecast, learn=True)
            np.testing.assert_array_equal(forecast, np.zeros((1, 2)))
            actual = (row[0] + row[1]) * row[2]
            use = bank.settle([actual, 0.], episode=i // 8)["selected"]
            if 0 in use:
                self.assertFalse(use[0]["applied"])
                selected += 1
            if selected < config.min_uses:
                self.assertFalse(left.operator_bank.operators())
        self.assertTrue(left.operator_bank.operators())
        self.assertFalse(right.operator_bank.operators())
        self.assertFalse(bank.control.allowed())
        restored = pickle.loads(pickle.dumps(bank))
        restored.refit()
        self.assertFalse(restored.learners[0].operator_bank.operators())
        self.assertTrue(left.operator_bank.operators())

    def test_older_checkpoint_without_operator_state_stays_disabled(self):
        bank = WorldRuleBank(1)
        del bank.learners[0].operator_bank
        restored = pickle.loads(pickle.dumps(bank))
        restored.refit()
        restored.apply(np.ones((1, 1)), [1], np.zeros((1, 1)), learn=True)
        restored.settle([1.])
        self.assertIsNone(restored.learners[0].operator_bank)
