"""Fast-risk forecasts, one-event support and versioned admission."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch.online_value import OnlineValueHead
from core.arch.readout import ReadoutBank
from core.arch.types import Signal, State


class _Field:
    read_only = False
    pain_gamma = .8
    value_gamma = .98

    def __init__(self, *, base=0., horizon=1, target="horizon"):
        self.pain = base
        self.pain_horizon = horizon
        self.effective_risk_target = target

    def predict_batch(self, states):
        return np.full(len(states), self.pain), np.zeros(len(states))

    def fit(self, transitions):
        self.pain = 1.


def risk_bank(**kwargs):
    bank = ReadoutBank(_Field(**kwargs))
    bank.enable_fast_risk(OnlineValueHead(1, learning_rate=.1), scale=1., gate=True,
                          gate_warmup=2, gate_min_positive=2, control_review=True)
    return bank


class FastRiskEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.state = State([1.])
        self.batch = np.array([[1.]])
        self.terminal = Signal(pain=1., done=True)

    def train(self, bank):
        bank.fast_risk_head.weights[0] = .2
        for _ in range(2):
            bank.arrival_feedback().observe(self.state, self.terminal)
        self.assertGreater(bank.fast_risk_gate_value, 0.)
        bank.fast_risk_approved_version = bank.fast_risk_version
        self.assertTrue(bank.fast_risk_control_allowed())

    def test_refit_clears_credit_and_warmup_but_keeps_weights(self):
        bank = risk_bank()
        self.train(bank)
        version = bank.fast_risk_version
        weights = bank.fast_risk_head.weights.copy()
        bank.fit([])
        np.testing.assert_array_equal(bank.fast_risk_head.weights, weights)
        self.assertEqual(bank.fast_risk_steps, 2)
        self.assertGreater(bank.fast_risk_version, version)
        self.assertIsNone(bank.fast_risk_approved_version)
        self.assertEqual(bank.fast_risk_evidence_steps, 0)
        self.assertEqual(bank.fast_risk_positive_steps, 0)
        self.assertEqual(bank.fast_risk_gate_value, 0.)
        self.assertEqual(bank.predict_batch(self.batch)[0][0], 1.)
        bank.arrival_feedback().observe(self.state, self.terminal)
        self.assertEqual(bank.fast_risk_evidence_steps, 1)
        self.assertEqual(bank.fast_risk_base_mse, 0.)
        self.assertEqual(bank.fast_risk_gate_value, 0.)

    def test_replacing_head_cannot_inherit_authority_or_disable_review(self):
        bank = risk_bank()
        self.train(bank)
        bank.fast_risk_trial_version = bank.fast_risk_version
        new = OnlineValueHead(1)
        new.weights[0] = .3
        bank.enable_fast_risk(new)
        self.assertEqual(bank.fast_risk_head.weights[0], .3)
        self.assertIsNone(bank.fast_risk_trial_version)
        self.assertIsNone(bank.fast_risk_approved_version)
        self.assertTrue(bank.fast_risk_control_review)
        self.assertTrue(bank.fast_risk_use_gate)
        self.assertEqual(bank.fast_risk_evidence_steps, 0)
        self.assertEqual(bank.fast_risk_advantage, 0.)
        self.assertFalse(bank.fast_risk_control_allowed())

    def test_terminal_flush_uses_issued_predictions_and_counts_one_event(self):
        bank = risk_bank(horizon=8)
        episode = bank.arrival_feedback()
        for _ in range(7):
            episode.observe(self.state, Signal())
        self.assertEqual(bank.fast_risk_steps, 0)
        episode.observe(self.state, self.terminal)
        self.assertEqual(bank.fast_risk_evidence_steps, 8)
        self.assertEqual(bank.fast_risk_head.updates, 8)
        self.assertEqual(bank.fast_risk_positive_steps, 1)
        self.assertEqual(bank.fast_risk_base_mse, 1.)
        self.assertEqual(bank.fast_risk_cand_mse, 1.)
        self.assertEqual(bank.fast_risk_gate_value, 0.)

    def test_refit_discards_pending_old_forecasts(self):
        bank = risk_bank(horizon=4)
        episode = bank.arrival_feedback()
        episode.observe(self.state, Signal())
        bank.fit([])
        episode.observe(self.state, self.terminal)
        self.assertEqual(bank.fast_risk_steps, 1)
        self.assertEqual(bank.fast_risk_base_mse, 0.)

    def test_td_bootstrap_is_not_positive_evidence(self):
        bank = risk_bank(base=.5, target="td")
        for _ in range(4):
            episode = bank.arrival_feedback()
            for step in range(16):
                episode.observe(self.state, Signal(done=step == 15))
        self.assertEqual(bank.fast_risk_steps, 64)
        self.assertEqual(bank.fast_risk_positive_steps, 0)
        self.assertEqual(bank.fast_risk_gate_value, 0.)
        bank.observe_transition(self.state, self.state, self.terminal)
        self.assertEqual(bank.fast_risk_positive_steps, 1)

    def test_weak_gate_interpolates_the_fully_clipped_candidate(self):
        bank = risk_bank(base=.2)
        bank.fast_risk_head.weights[0] = 100.
        batch = np.array([[1.], [-1.]])
        bank.fast_risk_gate_value = 1.
        np.testing.assert_allclose(bank.predict_batch(batch)[0], [.7, 0.])
        bank.fast_risk_gate_value = .01
        np.testing.assert_allclose(bank.predict_batch(batch)[0], [.205, .198])

    def test_control_is_separate_from_prediction_and_expires_on_update(self):
        bank = risk_bank()
        bank.fast_risk_head.weights[0] = .2
        with patch.object(bank.fast_risk_head, "predict", side_effect=AssertionError):
            bank.fast_risk_trial_version = bank.fast_risk_version
            self.assertEqual(bank.decision_batch(self.batch)[0][0], 0.)
            bank.fast_risk_trial_version = None
            bank.fast_risk_gate_value = .5
            self.assertEqual(bank.decision_batch(self.batch)[0][0], 0.)
            self.assertFalse(bank.fast_risk_intervened)
        self.assertAlmostEqual(bank.predict_batch(self.batch)[0][0], .1)
        bank.fast_risk_trial_version = bank.fast_risk_version
        self.assertAlmostEqual(bank.decision_batch(self.batch)[0][0], .1)
        self.assertTrue(bank.fast_risk_intervened)
        bank.fast_risk_approved_version = bank.fast_risk_version
        bank.arrival_feedback().observe(self.state, self.terminal)
        self.assertIsNone(bank.fast_risk_approved_version)
        self.assertIsNone(bank.fast_risk_trial_version)
        self.assertFalse(bank.fast_risk_control_allowed())

    def test_frozen_calibration_is_evidence_only(self):
        for target in ("td", "horizon"):
            with self.subTest(target=target):
                bank = risk_bank(target=target)
                bank.enable_fast(OnlineValueHead(1))
                bank.fast_risk_head.weights[0] = .25
                frozen = bank.shadow_readout()
                self.assertTrue(frozen.read_only)
                self.assertIsNone(frozen.arrival_feedback())
                for _ in range(2):
                    frozen.arrival_feedback(calibrate=True).observe(self.state, self.terminal)
                self.assertEqual(frozen.fast_risk_evidence_steps, 2)
                self.assertEqual(frozen.fast_risk_positive_steps, 2)
                self.assertGreater(frozen.fast_risk_gate_value, 0.)
                self.assertEqual(frozen.fast_risk_version, bank.fast_risk_version)
                self.assertEqual(frozen.fast_risk_steps, 0)
                self.assertEqual(bank.fast_risk_evidence_steps, 0)
                self.assertEqual(bank.fast_risk_head.updates, 0)
                self.assertEqual(bank.fast_head.updates, 0)
                bank.adopt_fast_risk_evidence(frozen)
                self.assertEqual(bank.fast_risk_evidence_steps, 2)
                self.assertEqual(bank.fast_risk_gate_value, frozen.fast_risk_gate_value)
                self.assertFalse(bank.fast_risk_control_allowed())
                bank.fit([])
                with self.assertRaises(ValueError):
                    bank.adopt_fast_risk_evidence(frozen)


if __name__ == "__main__":
    unittest.main()
