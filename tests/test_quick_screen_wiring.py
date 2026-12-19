"""Screening schedules factual trials but cannot itself authorize control."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import build_search_system
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rules import ProductWorld, system_for


class QuickScreenWiringTests(unittest.TestCase):
    def test_opt_in_keeps_same_trial_budget_and_requires_review(self):
        with self.assertRaisesRegex(ValueError, "world_rule_quick_screen requires residual_rules"):
            build_search_system(ProductWorld, world_rule_quick_screen=True)
        plain = system_for().world.rule_bank
        screened = system_for(world_rule_quick_screen=True).world.rule_bank
        self.assertIsNone(plain.control)
        self.assertFalse(screened.control.allowed())
        self.assertEqual(len(screened.learners), 2)
        for old, new in zip(plain.learners, screened.learners, strict=True):
            self.assertIsNone(old.quick_screen)
            self.assertIsNotNone(new.quick_screen)
            self.assertEqual((old.trials, old.capacity), (new.trials, new.capacity))
        self.assertIsNot(screened.learners[0].quick_screen, screened.learners[1].quick_screen)

    def test_an_active_screened_rule_has_no_implicit_control(self):
        bank = WorldRuleBank(1, quick_screen=True)
        learner, = bank.learners
        term = ("copy", "x0")
        winner = learner._compile(term)
        learner.expressions[winner.rule_id] = term
        winner.status = "active"
        learner.recent[winner.rule_id].append(1.)
        x = np.array([[2.]])
        forecast = np.zeros_like(x)
        bank.apply(x, [0], forecast)
        np.testing.assert_array_equal(forecast, [[0.]])
        bank.apply(x, [0], forecast, learn=True)
        np.testing.assert_array_equal(forecast, [[0.]])
        feedback = bank.settle([2.])
        self.assertEqual(feedback["selected"][0]["gain"], 4.)
        self.assertFalse(feedback["selected"][0]["applied"])
        self.assertFalse(bank.control.allowed())

    def test_fitting_and_frozen_evaluation_do_not_settle_extra_trials(self):
        system = system_for(world_rule_quick_screen=True)
        bank = system.world.rule_bank
        warm = system.collect_round(96)
        system.fit(warm)
        rows = system.collect_round(160)
        facts = [r.info["rule_feedback"] for r in rows if not r.signal.done]
        self.assertEqual(len(facts), 150)
        self.assertTrue(any(f["selected"] for f in facts))
        self.assertFalse(any(use["applied"] for f in facts for use in f["selected"].values()))
        self.assertTrue(any(m.serial for m in bank.learners))
        self.assertEqual([m.clock for m in bank.learners], [150, 150])
        self.assertTrue(all(len(m.quick_screen.history) == 2*m.window for m in bank.learners))
        frozen = pickle.dumps(bank)
        system.evaluate(worlds=2, seed_base=5000)
        self.assertEqual(pickle.dumps(bank), frozen)
        before = [m.archive.revision for m in bank.learners]
        screen_type = type(bank.learners[0].quick_screen)
        with patch.object(screen_type, "refit", autospec=True, side_effect=screen_type.refit) as refit:
            system.fit(warm + rows)
        self.assertEqual([id(call.args[0]) for call in refit.call_args_list],
                         [id(m.quick_screen) for m in bank.learners])
        self.assertEqual([m.archive.revision for m in bank.learners], [v + 1 for v in before])
        self.assertEqual([m.clock for m in bank.learners], [150, 150])
        self.assertFalse(any(m.quick_screen.history for m in bank.learners))

    def test_cancellation_and_legacy_snapshots(self):
        bank = WorldRuleBank(1, quick_screen=True)
        x = np.array([[1.]])
        learner, = bank.learners
        ticket = learner.quick_screen.ticket(learner, ("copy", "x0"), 1.)
        learner.quick_screen.batch.append(ticket)
        before = pickle.dumps(learner.quick_screen)
        bank.apply(x, [0], np.zeros_like(x), learn=True)
        pending = learner.quick_screen.pending
        self.assertTrue(pending)
        with self.assertRaisesRegex(RuntimeError, "pending forecast"):
            bank.refit()
        self.assertEqual(learner.archive.revision, 0)
        self.assertIsNotNone(learner.pending)
        self.assertIs(learner.quick_screen.pending, pending)
        bank.cancel()
        self.assertEqual(before, pickle.dumps(learner.quick_screen))
        self.assertEqual(learner.clock, 0)
        legacy = WorldRuleBank(1)
        del legacy.learners[0].quick_screen
        restored = pickle.loads(pickle.dumps(legacy))
        restored.refit()
        self.assertIsNone(restored.learners[0].quick_screen)
        self.assertEqual(restored.learners[0].archive.revision, 0)
        restored.apply(x, [0], np.zeros_like(x), learn=True)
        restored.settle([1.])
        self.assertEqual(restored.learners[0].clock, 1)

    def test_pending_trial_blocks_model_changes_before_a_refit(self):
        system = system_for(world_rule_quick_screen=True)
        rows = system.collect_round(32)
        encoded = system.fit(rows)
        world = system.world
        bank = world.rule_bank
        weights = world.weights
        version = bank.control.version
        bank.apply(np.zeros((1, 2)), [0], np.zeros((1, 2)), learn=True)
        with self.assertRaisesRegex(RuntimeError, "pending forecast"):
            world.fit(encoded)
        self.assertIs(world.weights, weights)
        self.assertEqual(bank.control.version, version)
        self.assertTrue(all(learner.pending is not None for learner in bank.learners))
        bank.cancel()
        world.fit(encoded)
        self.assertEqual(bank.control.version, version + 1)
