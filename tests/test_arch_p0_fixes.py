"""Unit tests for the P0 online normalization, fast-risk gate, and stage discovery fixes."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import Signal, StageBridge, State, build_search_system
from core.arch.online_value import OnlineValueHead
from core.arch.readout import ReadoutBank
from core.arch.stage_bridge import PassageCredit, StageMacroEdge
from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory
from core.arch.stage_values import ArrivalValue


class _ZeroRiskField:
    pain_gamma = 0.8
    value_gamma = 0.98
    effective_risk_target = "horizon"
    pain_horizon = 1

    def __init__(self) -> None:
        self.read_only = False

    def predict_batch(self, states: np.ndarray):
        states = np.asarray(states, dtype=float)
        return np.zeros(len(states), dtype=float), np.zeros(len(states), dtype=float)

    def predict_risk_actions(self, states: np.ndarray):
        return np.zeros((len(states), 2), dtype=float)

    def fit(self, transitions):
        return None


class P0FixesTests(unittest.TestCase):
    def test_online_head_retains_correction_power_with_large_drift_columns(self) -> None:
        head = OnlineValueHead(4, learning_rate=0.1)
        # Seed an early opposite-sign bias on coordinate 0.
        head.weights[0] = 0.5
        # Now coordinate 1, 2, 3 carry large monotonically growing values (e.g. timer + copies).
        x = np.asarray([0.5, 400.0, 399.0, 398.0], dtype=float)
        before_w0 = float(head.weights[0])
        head.update(x, -1.0)
        delta_w0 = before_w0 - float(head.weights[0])
        # Old global 1/(1+x.x) normalization would yield ~1e-7; per-dim RMS stays > 1e-3.
        self.assertGreater(delta_w0, 5e-3)
        # Step on prediction at x remains strictly bounded by learning_rate * |error|.
        head2 = OnlineValueHead(4, learning_rate=0.1)
        p0 = float(head2.predict(x)[0])
        head2.update(x, 1.0)
        p1 = float(head2.predict(x)[0])
        self.assertLessEqual(abs(p1 - p0), 0.1 + 1e-9)
        head2.reset()
        self.assertEqual(float(np.linalg.norm(head2.rms_sq)), 0.0)
        self.assertEqual(head2.updates, 0)

    def test_fast_risk_gate_blocks_unverified_bias_and_opens_on_real_gain(self) -> None:
        bank = ReadoutBank(_ZeroRiskField())
        head = OnlineValueHead(2, learning_rate=0.2, clip=2.0)
        bank.enable_fast_risk(
            head,
            scale=1.0,
            gate=True,
            gate_alpha=0.2,
            gate_deadzone=0.05,
            gate_warmup=6,
            gate_min_positive=2,
            residual_deadzone=1e-3,
        )
        # 1) Spurious bias on safe states must NOT open the gate.
        head.weights[:] = np.asarray([0.05, 0.0])
        safe = State(np.asarray([1.0, 0.0]))
        for _ in range(10):
            bank.observe_transition(safe, safe, Signal(dopamine=0.0, pain=0.0, done=True))
        self.assertEqual(bank.fast_risk_gate_value, 0.0)
        pain_safe, _ = bank.predict_batch(np.asarray([[1.0, 0.0]]))
        self.assertAlmostEqual(float(pain_safe[0]), 0.0, places=9)

        # 2) Consistent real pain prediction opens the gate after warmup & positive events.
        bank.reset_head()
        risky = State(np.asarray([0.0, 1.0]))
        for _ in range(20):
            bank.observe_transition(risky, risky, Signal(dopamine=0.0, pain=1.0, done=True))
        self.assertGreater(bank.fast_risk_gate_value, 0.0)
        self.assertGreaterEqual(bank.fast_risk_positive_steps, 2)
        pain_risky, _ = bank.predict_batch(np.asarray([[0.0, 1.0]]))
        self.assertGreater(float(pain_risky[0]), 0.05)

    def test_fast_risk_residual_deadzone_zeros_micro_noise(self) -> None:
        bank = ReadoutBank(_ZeroRiskField())
        head = OnlineValueHead(2, learning_rate=0.0)
        head.weights[:] = np.asarray([1e-4, 0.0])
        bank.enable_fast_risk(
            head, scale=1.0, gate=False, residual_deadzone=1e-3,
        )
        pain, _ = bank.predict_batch(np.asarray([[1.0, 0.0], [-1.0, 0.0]]))
        np.testing.assert_allclose(pain, [0.0, 0.0])

    def test_factory_enables_fast_risk_gate_by_default(self) -> None:
        class _DummyEnv:
            action_space = (0, 1)
            obs_dim = 2
            def reset(self):
                return np.zeros(2, dtype=float)
            def step(self, action):
                return np.zeros(2, dtype=float), 0.0, False, {}

        system = build_search_system(lambda seed: _DummyEnv(), fast_risk=True)
        self.assertTrue(system.value.fast_risk_use_gate)
        self.assertGreater(system.value.fast_risk_residual_deadzone, 0.0)

    def test_stage_discovery_accumulates_credit_under_arrival_return_guard(self) -> None:
        bridge = StageBridge(demand_review=True, guard_stage_return=True,
                             split_credit=True, reward_mode="first")
        bridge._obs_dim = bridge._ext_dim = 2
        bridge._medians = np.zeros(2)
        bridge._jump_thresholds = np.full(2, 0.5)
        bridge.admitted = {"jump_0": 1.0}
        bridge._stage_edges["start"] = [
            StageMacroEdge("start", "jump_0", 0, 0.5, True, 3.0, 0.5, 4,
                           source_support=8, safe_support=4,
                           arrival=ArrivalValue(4, 3.0, 3.0)),
        ]
        # Arrival-return guard flags jump_0 as low-return.
        bridge._arrival_stats = {"jump_0": (5, -1.5)}

        entry = np.array([0.0, 0.0])
        target = np.array([1.0, 0.0])
        key = None
        for _ in range(3):
            bridge.begin_episode(entry)
            # Epistemic demand is retained despite arrival-return guard...
            self.assertIsNotNone(bridge.demand)
            self.assertEqual(bridge.demand.stage_signal, "jump_0")
            key = bridge.return_key(bridge.demand)
            # ...while action bonus remains gated to zero.
            self.assertEqual(bridge.demand_price(), 0.0)
            self.assertEqual(bridge.stage_bonus(target[None])[0], 0.0)
            bridge.record_decision(entry, 1, {1: target})
            bridge.observe_step(entry, target, Signal(dopamine=1.0), False, action=1)

        # Passage credit accumulated even while guarded!
        credit = bridge.passage_credit.get(key)
        self.assertIsNotNone(credit)
        self.assertEqual(credit.attempts, 3)
        self.assertEqual(credit.arrivals, 3)

        # Once arrival return turns non-negative, accumulated credit is immediately usable.
        bridge._arrival_stats = {"jump_0": (6, 0.5)}
        bridge.begin_episode(entry)
        self.assertGreater(bridge.demand_price(), 0.0)
        self.assertGreater(bridge.stage_bonus(target[None])[0], 0.0)

    def test_partition_change_revalidates_consistent_credit_and_rejects_mismatch(self) -> None:
        bridge = StageBridge(demand_review=True, split_credit=True, min_support=3)
        bridge._obs_dim = bridge._ext_dim = 2
        bridge._medians = np.zeros(2)
        bridge._jump_thresholds = np.full(2, 0.5)
        bridge.admitted = {"jump_0": 1.0}

        # Old verified route used threshold 0.20 on factor 0.
        old_key = bridge._route("start", "jump_0", 0, True, False, 0.20)
        bridge.passage_credit[old_key] = PassageCredit(attempts=6, realized=6, arrivals=6)

        # After partition shift, threshold moved to 0.25 (schema changed too).
        bridge._jump_thresholds[0] = 0.6
        new_edge = StageMacroEdge("start", "jump_0", 0, 0.25, True, 3.0, 0.5, 4,
                                  source_support=8, safe_support=4,
                                  arrival=ArrivalValue(4, 3.0, 3.0))
        bridge._stage_edges["start"] = [new_edge]
        new_key = bridge._route("start", "jump_0", 0, True, False, 0.25)

        # Build 4 reaching passages where x0=0.40 (satisfies both 0.20 and 0.25)
        # and 4 non-reaching passages where x0=0.0 (satisfies neither).
        trajs = tuple(
            Trajectory((
                StageStep(((0, 0.40), (1, 0.0)), ()),
                StageStep(((0, 0.40), (1, 0.0)), ("jump_0",)),
                StageStep(((0, 0.40), (1, 0.0)), (), "terminal"),
            )) for _ in range(4)
        ) + tuple(
            Trajectory((
                StageStep(((0, 0.0), (1, 0.0)), ()),
                StageStep(((0, 0.0), (1, 0.0)), (), "terminal"),
            )) for _ in range(4)
        )
        bridge.memory = build_passage_memory(trajs, bridge.admitted, (0,))
        count = bridge._revalidate_credit(trajs)
        self.assertEqual(count, 1)
        self.assertIn(new_key, bridge.passage_credit)
        self.assertGreater(bridge.passage_credit[new_key].weight(0.5, bridge.min_factor_support), 0.0)

        # Unrelated predicate (factor 1 >= 0.5 never agrees with old factor 0) must NOT steal credit.
        bad_edge = StageMacroEdge("start", "jump_0", 1, 0.5, True, 3.0, 0.5, 4,
                                  source_support=8, safe_support=4,
                                  arrival=ArrivalValue(4, 3.0, 3.0))
        bridge._stage_edges["start"] = [bad_edge]
        bad_key = bridge._route("start", "jump_0", 1, True, False, 0.5)
        self.assertEqual(bridge._revalidate_credit(trajs), 0)
        self.assertNotIn(bad_key, bridge.passage_credit)


if __name__ == "__main__":
    unittest.main()
