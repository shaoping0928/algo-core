from dataclasses import replace
import pickle
import unittest

import numpy as np

from core.arch import RegisterConfig, Signal, StateTransition
from core.arch.decision_registers import DecisionRegisters
from core.arch.local_value import design_key
from core.arch.reference import FittedQ
from core.arch.register_feedback import DelayedCredit, ReadGain
from tests.test_decision_registers import build, state
from tests.test_register_delayed import atoms, episode


def samples():
    # The shared linear predictor cannot represent this middle group.
    return [StateTransition(state(x), a, state(0), Signal(float(a == (x != 0)), done=True),
                            10*i+2*x+a, 0)
            for x, n in ((-1, 32), (0, 8), (1, 32)) for i in range(n) for a in (0, 1)]


class LocalValueTests(unittest.TestCase):
    def test_readout_only_and_capacity(self):
        shared = FittedQ(1, (0, 1))
        local = FittedQ(1, (0, 1), local_value_capacity=1)
        rows = samples()
        for model in (shared, local):
            model.fit(rows)
        np.testing.assert_array_equal(local.weights, shared.weights)
        np.testing.assert_array_equal(local.target_weights, shared.target_weights)
        self.assertEqual(shared.q_values(state(0)).argmax(), 1)
        self.assertEqual(local.q_values(state(0)).argmax(), 0)
        self.assertEqual(len(local.local_residuals), 1)
        self.assertEqual(design_key([0.]), design_key([-0.]))
        np.testing.assert_array_equal(local.q_values(state(2)), shared.q_values(state(2)))
        report = local.local_value_diagnostics(rows)
        self.assertEqual(report["groups"], 1)
        self.assertGreater(report["hits"], 0)
        self.assertGreater(report["flipped"], 0)
        self.assertLessEqual(report["hit_rate"], 1.0)
        self.assertEqual(shared.local_value_diagnostics(rows)["queries"], 0)
        local.fit([r for r in rows if r.action == 0])
        self.assertFalse(local.local_residuals)

    def test_no_credit_from_duplicates_or_imagination(self):
        with self.assertRaises(ValueError):
            FittedQ(1, (0, 1), local_value_capacity=-1)
        local = FittedQ(1, (0, 1), local_value_capacity=128)
        rows = samples()
        local.fit([r for r in rows if r.action == 0],
                  imagined=[r for r in rows if r.action == 1])
        self.assertFalse(local.local_residuals)
        local.fit([replace(r, episode=0, step=i) for i, r in enumerate(rows)] * 2)
        self.assertFalse(local.local_residuals)
        local.fit([rows[0], rows[1]] * 10)
        self.assertFalse(local.local_residuals)

    def test_isolation_from_operating_credit_and_frozen_inference(self):
        m = build(RegisterConfig(feedback="history", reinterpret=True))
        m.value.local_value_capacity = 32
        m.fit(m.collect_round(64*6))
        self.assertEqual(m._register_evidence.local_value_capacity, 0)
        self.assertFalse(m._register_evidence.local_residuals)
        saved = pickle.dumps(m.value.local_residuals)
        m.evaluate(4)
        self.assertEqual(saved, pickle.dumps(m.value.local_residuals))


class PredictivePairTests(unittest.TestCase):
    def test_prior_real_pair_required_and_no_credit_inflation(self):
        value = build().value
        def review(rows, enabled=True):
            return DelayedCredit.review(rows, value, conditioning="history",
                                        explore_pairs=True, predictive_pairs=enabled)
        rows = []
        for i in range(64):
            a, b = i % 2, (i // 2) % 2
            rows.extend(episode(i, a, a ^ b, peer=10+b, both=i == 0))
        self.assertFalse(review(rows[:4]).pair_forecast)
        self.assertFalse(review(rows[4:]).pair_forecast)
        result = review(rows[::-1]+rows)
        key = atoms(42), (atoms(0), atoms(10))
        self.assertEqual(set(result.pair_forecast), {key})
        self.assertGreater(result.pair_forecast[key].correction, 0.)
        self.assertEqual(result.pair_forecast[key].support, 15)
        self.assertEqual(replace(result, pair_forecast={}), review(rows, False))
        self.assertFalse(review([r for i in range(64)
                                 for r in episode(i, i%2, i%2, peer=10+i%2,
                                                  both=i == 0)]).pair_forecast[key].correction)

    def test_forecast_spends_only_spare_budget(self):
        with self.assertRaises(ValueError):
            RegisterConfig(predictive_pairs=True)
        cfg = RegisterConfig(feedback="history", second="adaptive", explore_pairs=True,
                             predictive_pairs=True)
        model = DecisionRegisters(cfg, [(0, 0)])
        gain = ReadGain()
        for _ in range(10):
            gain.add(.4)
        model.delayed.pair_forecast[atoms(42), (atoms(0), atoms(10))] = gain

        def trial():
            session = model.episode(0)
            return [session.decide(state(x))[1] for x in (0, 10, 42)][-1]

        event = trial()
        self.assertEqual(event.forecast_support, 10)
        self.assertEqual({event.source, event.second_source}, {0, 1})
        self.assertEqual(event.operations, 2)
        self.assertEqual(event.pair_effect, 0.)
        model.retention[atoms(42)[0]] = 1.
        event = trial()
        self.assertTrue(event.written)
        self.assertFalse(event.read)
        self.assertFalse(event.second_read)
        self.assertLessEqual(event.operations, 2)
