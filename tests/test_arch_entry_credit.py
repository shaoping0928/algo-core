"""Only a real, subsequently observed exit can change entry confidence."""
from dataclasses import replace
import unittest

import numpy as np

from core.arch import Signal, SystemConfig, build_search_system
from tests.test_arch_concepts import NestedStream
from core.arch.entry_credit import EntryCreditBook, INITIAL_CREDIT
from tests.test_arch_entry_advisor import setup, plan


class CreditTests(unittest.TestCase):
    def setUp(self):
        self.planner, self.adv = setup(False)
        a = self.adv
        a.system.stage_bridge = self.planner.stage_bridge
        a.system.stage_bridge.read_only = False
        self.planner.entry_advisor = a
        a.mode = "adaptive"
        a.book = EntryCreditBook()
        model, values = a.rules["jump_0"]
        a.rules["jump_0"] = (replace(model, labels=("terminal", "jump_0")), values)
        a.trial.forecasts["jump_0"] = a.rules["jump_0"][0]
        a.book.bind(a.trial, a.rules)
        self.credit = a.book.rules["jump_0"]

    def cross(self, reward=0.):
        self.adv.observe(np.array([0., 1.]), np.array([4., 0.]), Signal(dopamine=reward), False)

    def test_credit_once_per_real_outcome(self):
        self.cross(100.)
        self.assertEqual(self.credit.count, 0)
        self.cross()
        self.assertEqual(self.credit.count, 1)
        self.assertGreater(self.credit.weight, INITIAL_CREDIT)
        self.assertEqual(self.credit.gain, .5)
        self.adv.observe(np.zeros(2), np.zeros(2), Signal(dopamine=100., done=True), True)
        self.assertEqual(self.credit.count, 2)
        self.assertLess(self.credit.weight, .05)
        self.assertEqual(self.credit.gain, -1.)
        self.assertIsNone(self.adv.book.settle("terminal"))

    def test_environment_done_wins_over_reset_motion(self):
        self.cross()
        self.adv.observe(np.zeros(2), np.array([4., 0.]), Signal(), True)
        self.assertEqual(self.credit.count, 1)
        self.assertLess(self.credit.gain, 0.)
        self.assertIsNone(self.adv.book.pending)

    def test_freeze_cancel_and_no_simulated_writes(self):
        self.cross()
        self.adv.begin()
        self.assertIsNone(self.adv.book.pending)
        self.adv.system.stage_bridge.read_only = True
        self.cross()
        self.cross()
        plan(self.planner)
        self.assertEqual(self.credit.count, 0)
        self.assertIsNone(self.adv.book.pending)

    def test_definition_change_invalidates_forecast_and_credit(self):
        self.cross()
        self.cross()
        a = self.adv
        a.book.bind(a.trial, a.rules)
        self.assertIs(a.book.rules["jump_0"], self.credit)
        model = a.trial.forecasts["jump_0"]
        a.trial.forecasts["jump_0"] = replace(model, expanded=replace(model.expanded, threshold=.6))
        a.book.bind(a.trial, a.rules)
        self.assertIsNone(a.book.pending)
        self.assertEqual(a.book.rules["jump_0"].weight, INITIAL_CREDIT)
        self.assertEqual(a.book.rules["jump_0"].count, 0)


    def test_evaluation_preserves_real_pending_and_history(self):
        self.cross()
        a = self.adv
        live = a.trial
        pending = a.book.pending
        with a.system.stage_bridge.evaluation(), a.evaluation():
            a.begin()
            self.cross()
            self.cross()
            self.assertEqual(a.trial.detector._step_index, 2)
            self.assertIs(a.book.pending, pending)
        self.assertIs(a.trial, live)
        self.assertEqual(live.detector._step_index, 1)
        self.cross()
        self.assertEqual(self.credit.count, 1)

    def test_system_uses_adaptive_mode_without_probe_hooks(self):
        cfg = SystemConfig(max_episode_steps=8, stage_entry_mode="adaptive")
        system = build_search_system(NestedStream, cfg, stage_search=True, concept_growth=True,
                                     node_circuit_gpu=False, n_trees=2, ensemble_rounds=1)
        self.assertIs(system.planner.entry_advisor, system.entry_advisor)
        self.assertIsNotNone(system.entry_advisor.book)
        self.assertFalse(system.entry_advisor.trace)
        system.fit(system.collect_round(96))
        self.assertEqual(system.entry_advisor.trial.stop, 96)
        system.evaluate(worlds=1)
        self.assertEqual(system.entry_advisor.updates, [])
