"""Unit tests for independent split-growing value rules."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.boundary_rules import BoundaryLiteral
from core.arch.forest_field import LocalForestValue
from core.arch.types import Signal, State, StateTransition
from core.arch.value_rules import (
    EnsembleValueRuleSet,
    ValueRule,
    ValueRuleSet,
)


def _make_transition(ep: int, step: int, coords: list[float], dop: float, done: bool = False) -> StateTransition:
    arr = np.asarray(coords, dtype=float)
    st = State(vector=arr)
    nxt = State(vector=arr.copy())
    return StateTransition(
        episode=ep,
        step=step,
        state=st,
        action=0,
        next_state=nxt,
        signal=Signal(pain=1.0 if done else 0.0, dopamine=dop, done=done),
    )


class ValueRulesTests(unittest.TestCase):
    def test_split_growth_preserves_unmodified_outer_region(self) -> None:
        rng = np.random.RandomState(0)
        rules = ValueRuleSet(
            max_depth=4, min_leaf=8, lr=0.4, rules_per_round=12,
            init_rules=24, max_rules=128, col_subsample=1.0, cand_credit=0.25, seed=0,
        )
        # Round 1: inner corridor |x0| <= 0.2 has value ~10, outer |x0| >= 0.5 has value ~2
        x_in = rng.uniform(-0.2, 0.2, size=(120, 2))
        x_out = np.vstack([
            rng.uniform(-0.9, -0.5, size=(60, 2)),
            rng.uniform(0.5, 0.9, size=(60, 2)),
        ])
        X1 = np.vstack([x_in, x_out])
        y1 = np.concatenate([np.full(120, 10.0), np.full(120, 2.0)])
        rules.fit(X1, y1)

        outer_probe = np.array([[-0.7, 0.0], [0.7, 0.0]])
        inner_probe = np.array([[0.0, 0.0]])
        outer_r1 = rules.predict(outer_probe)
        self.assertLess(float(np.mean(outer_r1)), 4.0)
        self.assertGreater(float(rules.predict(inner_probe)[0]), 8.0)

        # Round 2: corridor-dominated replay with higher targets (14.0), sparse outer
        x_in2 = rng.uniform(-0.2, 0.2, size=(200, 2))
        x_out2 = np.vstack([
            rng.uniform(-0.9, -0.5, size=(10, 2)),
            rng.uniform(0.5, 0.9, size=(10, 2)),
        ])
        X2 = np.vstack([x_in2, x_out2])
        y2 = np.concatenate([np.full(200, 14.0), np.full(20, 2.0)])
        rules.fit(X2, y2)

        outer_r2 = rules.predict(outer_probe)
        # Outer rules must not be overwritten upward by corridor-only shift
        self.assertAlmostEqual(float(np.mean(outer_r2)), float(np.mean(outer_r1)), delta=2.0)

    def test_slow_consolidation_promotes_consistent_and_decays_contradicted(self) -> None:
        rng = np.random.RandomState(1)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=6,
            init_rules=10, max_rules=64, col_subsample=1.0, cand_credit=0.20,
            seed=1, quality_gate=False,
        )
        X = rng.uniform(-1.0, 1.0, size=(160, 2))
        y = np.where(X[:, 0] > 0.0, 10.0, 0.0)
        rules.fit(X, y)

        # Round 2 adds new candidate rules at cand_credit = 0.20
        y2 = np.where(X[:, 0] > 0.0, 14.0, -2.0)
        rules.fit(X, y2)
        young = [r for r in rules.rules if r.age == 0]
        self.assertTrue(young)
        self.assertTrue(all(r.credit <= 0.20 + 1e-9 for r in young))

        # Consistent follow-up round promotes young rules slowly (+0.05)
        rules.fit(X, y2)
        promoted = [r for r in young if r.credit > 0.20]
        self.assertTrue(promoted)
        self.assertTrue(all(r.credit <= 0.26 for r in promoted))

    def test_grace_window_protects_new_candidates_at_capacity(self) -> None:
        rng = np.random.RandomState(2)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=6, lr=0.35, rules_per_round=8,
            init_rules=16, max_rules=20, col_subsample=1.0, cand_credit=0.20,
            grace_age=3, seed=2, quality_gate=False,
        )
        X = rng.uniform(-1.0, 1.0, size=(120, 2))
        y = 5.0 * X[:, 0] + 3.0 * np.abs(X[:, 1])
        rules.fit(X, y)
        # Boost initial rules above 0.20, then hit capacity on round 2
        for r in rules.rules:
            r.credit = 0.90
        y2 = y + np.where(X[:, 1] > 0.2, 4.0, -2.0)
        rules.fit(X, y2)
        self.assertLessEqual(len(rules.rules), 20)
        young = [r for r in rules.rules if r.age == 0]
        self.assertTrue(young)

    def test_predictive_rule_admitted(self) -> None:
        rng = np.random.RandomState(4)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=8,
            init_rules=16, max_rules=128, col_subsample=1.0,
            cand_credit=0.20, seed=4,
        )
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        y1 = 3.0 * X[:, 0]
        rules.fit(X, y1)
        # Round 2 shifts the target with a structure a conjunction can
        # explain out of sample; at least one candidate must be admitted.
        y2 = 9.0 * X[:, 0] + 7.0
        rules.fit(X, y2)
        young = [r for r in rules.rules if r.age == 0]
        self.assertGreater(rules.last_admitted, 0)
        self.assertTrue(young)
        self.assertGreaterEqual(min(r.credit for r in young), 0.20)

    def test_non_predictive_rule_rejected_on_probe(self) -> None:
        rng = np.random.RandomState(5)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=6,
            init_rules=12, max_rules=128, col_subsample=1.0,
            cand_credit=0.20, seed=5,
        )
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        y = np.where(X[:, 0] > 0.0, 10.0, 0.0)
        rules.fit(X, y)
        for _ in range(5):
            rules.fit(X, y)
        young = [r for r in rules.rules if r.age == 0]
        # With an already strong field there is nothing left for new rules
        # to explain out of sample: admitted candidates stay at low credit
        # and most are rejected outright.
        self.assertTrue(
            not young or max(r.credit for r in young) <= 0.35,
        )
        self.assertGreater(rules.last_rejected, 0)

    def test_base_value_stays_fixed_across_rounds(self) -> None:
        rng = np.random.RandomState(6)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=6,
            init_rules=12, max_rules=128, col_subsample=1.0, seed=6,
        )
        X = rng.uniform(-1.0, 1.0, size=(200, 2))
        y = 4.0 * X[:, 0]
        rules.fit(X, y)
        base = rules.base_value
        rules.fit(X, y + 5.0)
        rules.fit(X, y + 10.0)
        self.assertEqual(rules.base_value, base)

    def test_ensemble_probe_is_shared(self) -> None:
        rng = np.random.RandomState(7)
        ensemble = EnsembleValueRuleSet(
            n_groups=3, seed=7, max_depth=3, min_leaf=8, lr=0.4,
            rules_per_round=6, init_rules=12, max_rules=64,
            col_subsample=1.0, cand_credit=0.20,
        )
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        y = np.where(X[:, 0] > 0.0, 10.0, 0.0)
        ensemble.fit(X, y)
        for _ in range(3):
            ensemble.fit(X, y)
        self.assertIsNotNone(ensemble.weakness)
        for group in ensemble.groups:
            self.assertGreaterEqual(float(group.weakness or 0.0), 0.0)
            self.assertLessEqual(float(group.weakness or 0.0), 1.0)
        # A stable strong field must keep the diagnostic weakness low.
        self.assertLess(float(ensemble.weakness), 0.35)

    def test_boost_residual_rules_are_zero_mean(self) -> None:
        rng = np.random.RandomState(8)
        rows = []
        for ep in range(6):
            for step in range(25):
                x = rng.randn(4)
                done = step == 24 and abs(x[0]) > 0.5
                rows.append(_make_transition(
                    ep, step, [float(v) for v in x],
                    dop=1.0 if not done else 0.0, done=done,
                ))
        field = LocalForestValue(
            value_model="boost",
            risk_model="forest",
            use_boundary_rules=True,
            drop_drift=False,
            seed=8,
        )
        field.fit(rows)
        field.fit(rows)
        ensemble = field._value_rules
        self.assertIsNotNone(ensemble)
        for group in ensemble.groups:
            # The forest owns the target mean; the residual correction is
            # centered, so the rules' intercept must stay near zero instead
            # of re-adding the global mean.
            self.assertLess(abs(group.base_value), 1.0)

    def test_confidence_is_scale_aware_for_zero_mean_corrections(self) -> None:
        rng = np.random.RandomState(9)
        ensemble = EnsembleValueRuleSet(
            n_groups=3, seed=9, max_depth=3, min_leaf=8, lr=0.4,
            rules_per_round=6, init_rules=12, max_rules=64,
            col_subsample=1.0, cand_credit=0.20,
        )
        X = rng.uniform(-1.0, 1.0, size=(64, 2))
        # Simulate a zero-mean correction where groups mostly agree in
        # magnitude but differ slightly: the agreement must not collapse.
        values = np.array([0.12, -0.08, 0.10])
        for group, value in zip(ensemble.groups, values):
            group.predict = lambda states, v=value: np.full(len(states), v)
        mean, confidence = ensemble.predict_with_confidence(X)
        self.assertLess(abs(float(mean[0])), 0.1)
        self.assertGreater(float(confidence[0]), 0.4)

    def test_local_forest_value_supports_rules_mode(self) -> None:
        rng = np.random.RandomState(3)
        rows = []
        for ep in range(6):
            for step in range(25):
                x0 = float(rng.uniform(-0.8, 0.8))
                x1 = float(rng.uniform(-0.8, 0.8))
                done = step == 24 and abs(x0) > 0.5
                rows.append(_make_transition(ep, step, [x0, x1], dop=1.0 if not done else 0.0, done=done))
        field = LocalForestValue(
            value_model="rules",
            risk_model="forest",
            use_boundary_rules=True,
            drop_drift=False,
            seed=3,
        )
        field.fit(rows)
        field.fit(rows)
        probe = np.array([[0.0, 0.0], [0.7, 0.2], [-0.7, -0.2]])
        pain, val = field.predict_batch(probe)
        self.assertEqual(pain.shape, (3,))
        self.assertEqual(val.shape, (3,))
        self.assertIsInstance(field._value_rules, EnsembleValueRuleSet)
        self.assertTrue(np.all(np.isfinite(val)))


    def test_streak_gate_updates_when_quality_gate_is_off(self) -> None:
        rng = np.random.RandomState(11)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=6,
            init_rules=12, max_rules=128, col_subsample=1.0,
            cand_credit=0.20, seed=11, quality_gate=False, min_streak=2,
        )
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        y = np.where(X[:, 0] > 0.0, 10.0, 0.0)
        for _ in range(4):
            rules.fit(X, y)
        streaks = [int(getattr(rule, "streak", 0)) for rule in rules.rules]
        self.assertGreater(max(streaks), 0)
        self.assertGreater(float(np.std(rules.predict(X))), 0.0)

    def test_inactive_rules_do_not_self_activate(self) -> None:
        rng = np.random.RandomState(12)
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        literals = (
            BoundaryLiteral(dim=0, magnitude=False, op="<", threshold=10.0),
            BoundaryLiteral(dim=1, magnitude=False, op="<", threshold=10.0),
        )
        rules = ValueRuleSet(min_streak=2, quality_gate=True)
        rules.base_value = 0.0
        rules.initialized = True
        rules.feature_dim = 2
        rules.rules = [
            ValueRule(literals=(literals[0],), delta=0.5, credit=1.0),
            ValueRule(literals=(literals[1],), delta=0.7, credit=1.0),
        ]
        rules._invalidate()
        targets = np.zeros(len(X))
        for _ in range(3):
            rules._evidence_update(X, targets)
            rules._invalidate()
        self.assertEqual([int(rule.streak) for rule in rules.rules], [0, 0])
        np.testing.assert_allclose(rules.predict(X), 0.0)

    def test_advance_streak_keeps_neutral_and_resets_on_negative(self) -> None:
        rule = ValueRule(literals=(), delta=1.0, streak=3)
        ValueRuleSet._advance_streak(rule, 0.0)
        self.assertEqual(rule.streak, 3)
        ValueRuleSet._advance_streak(rule, 1.0)
        self.assertEqual(rule.streak, 4)
        ValueRuleSet._advance_streak(rule, -1.0)
        self.assertEqual(rule.streak, 0)

    def test_probe_veto_counts_rejected_candidates(self) -> None:
        rng = np.random.RandomState(5)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=6,
            init_rules=12, max_rules=128, col_subsample=1.0,
            cand_credit=0.20, seed=5,
        )
        X = rng.uniform(-1.0, 1.0, size=(320, 2))
        y = np.where(X[:, 0] > 0.0, 10.0, 0.0)
        for _ in range(6):
            rules.fit(X, y)
        self.assertGreater(rules.last_rejected, 0)

    def test_missing_new_attributes_fall_back(self) -> None:
        rng = np.random.RandomState(14)
        rules = ValueRuleSet(
            max_depth=3, min_leaf=8, lr=0.4, rules_per_round=4,
            init_rules=8, max_rules=64, col_subsample=1.0, seed=14,
        )
        X = rng.uniform(-1.0, 1.0, size=(160, 2))
        y = np.where(X[:, 0] > 0.0, 5.0, 0.0)
        rules.fit(X, y)
        for attr in (
            "min_streak", "evidence_alpha", "credit_step", "min_rel_gain",
        ):
            if hasattr(rules, attr):
                delattr(rules, attr)
        self.assertTrue(np.all(np.isfinite(rules.predict(X))))
        rules._evidence_update(X, y)
        self.assertTrue(np.all(np.isfinite(rules.predict(X))))

    def test_refit_credits_ignores_streak_gated_inactive_rules(self) -> None:
        from core.arch.boundary_rules import BoundaryLiteral
        from core.arch.value_rules import ValueRule

        rng = np.random.RandomState(15)
        X = rng.uniform(-1.0, 1.0, size=(120, 2))
        y = np.where(X[:, 0] >= 0.0, 4.0, 0.0)
        rules = ValueRuleSet(min_leaf=8, min_streak=2, seed=15)
        rules.initialized = True
        rules.feature_dim = 2
        rules.rules = [
            ValueRule(
                literals=(BoundaryLiteral(dim=0, magnitude=False, op=">=", threshold=0.0),),
                delta=4.0, credit=0.5, streak=2,
            ),
            ValueRule(
                literals=(BoundaryLiteral(dim=0, magnitude=False, op="<", threshold=0.0),),
                delta=10.0, credit=0.25, streak=0,
            ),
        ]
        rules.refit_credits(X, y, damping=0.5, sweeps=3)
        self.assertGreater(rules.rules[0].credit, 0.5)
        self.assertAlmostEqual(rules.rules[1].credit, 0.25, places=9)

    def test_rules_mode_supports_nonzero_value_td_iters(self) -> None:
        rng = np.random.RandomState(16)
        rows = []
        for ep in range(6):
            for step in range(20):
                x0 = float(rng.uniform(-0.5, 0.5))
                x1 = float(rng.uniform(-0.5, 0.5))
                rows.append(_make_transition(ep, step, [x0, x1], dop=1.0, done=False))
        field = LocalForestValue(
            value_model="rules",
            value_target="td",
            value_td_iters=2,
            risk_model="forest",
            use_boundary_rules=False,
            drop_drift=False,
            seed=16,
        )
        field.fit(rows)
        _pain, val = field.predict_batch(np.array([[0.0, 0.0], [0.2, -0.2]]))
        self.assertEqual(val.shape, (2,))
        self.assertGreater(float(np.mean(val)), 5.0)


if __name__ == "__main__":
    unittest.main()
