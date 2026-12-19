import unittest

import numpy as np

from core.arch import (
    BoundaryLiteral,
    BoundaryRule,
    BoundaryRuleSet,
    DiverseColdStartBehavior,
    FittedQ,
    LineWalk,
    LocalForestValue,
    RidgeWorldModel,
    RiskAwareQPlanner,
    ScalarObjective,
    SequenceSearchPlanner,
    Signal,
    State,
    StateTransition,
    SystemConfig,
    TerminationModel,
    build_search_system,
    make_flappy_env,
)
from core.arch.types import advance_action_history


class SearchStackTests(unittest.TestCase):
    def test_diverse_cold_start_does_not_always_favour_action_zero(self):
        behavior = DiverseColdStartBehavior(None, (0, 1), 0.25, seed=0)
        favored = [0, 0]
        for _ in range(2000):
            behavior.begin_episode()
            probs = behavior._episode_probs
            favored[int(np.argmax(probs))] += 1
        self.assertGreater(favored[0], 800)
        self.assertGreater(favored[1], 800)

    def test_ridge_world_history_gating_and_batch_parity(self):
        rng = np.random.RandomState(0)
        lag0_rows = []
        lag2_rows = []
        for ep in range(4):
            hist = np.zeros(4, dtype=float)
            for step in range(15):
                x = rng.normal(0.0, 1.0, size=2)
                act = int(rng.randint(2))
                nxt0 = np.asarray([0.5 * x[0] + float(act), -0.3 * x[1]])
                nxt2 = np.asarray([0.5 * x[0] + float(hist[1]), -0.3 * x[1]])
                lag0_rows.append(StateTransition(
                    State(x), act, State(nxt0), Signal(dopamine=1.0), ep, step,
                    history=hist.copy(),
                ))
                lag2_rows.append(StateTransition(
                    State(x), act, State(nxt2), Signal(dopamine=1.0), ep, step,
                    history=hist.copy(),
                ))
                hist = advance_action_history(hist, act, 4)

        w0 = RidgeWorldModel(2, (0, 1), history_dim=4, ridge=1e-6)
        w0.fit(lag0_rows)
        self.assertEqual(w0.active_history_dim, 0)

        w2 = RidgeWorldModel(2, (0, 1), history_dim=4, ridge=1e-6)
        w2.fit(lag2_rows)
        self.assertEqual(w2.active_history_dim, 4)

        probe_states = np.asarray([row.state.as_array() for row in lag2_rows[:6]])
        probe_actions = np.asarray([row.action for row in lag2_rows[:6]])
        probe_hists = np.asarray([row.history for row in lag2_rows[:6]])
        batched = w2.predict_batch(probe_states, probe_actions, probe_hists)
        single = np.stack([
            w2.predict(State(probe_states[i]), int(probe_actions[i]), probe_hists[i]).as_array()
            for i in range(len(probe_states))
        ])
        np.testing.assert_allclose(batched, single, atol=1e-12)

    def test_fitted_q_clip_z_and_history_conditioning(self):
        rows = []
        for ep in range(8):
            for step in range(12):
                delayed_action = (ep + step) % 2
                hist = np.asarray([0.0, 0.0, float(delayed_action), 0.0])
                clock = float(step)
                s = State(np.asarray([0.1 * ((step % 3) - 1), clock]))
                nxt = State(np.asarray([0.1 * ((step % 3) - 1), clock + 1.0]))
                dopamine = 2.0 if delayed_action == 1 else 0.0
                rows.append(StateTransition(
                    s, step % 2, nxt, Signal(dopamine=dopamine), ep, step, history=hist,
                ))
        fq = FittedQ(
            2, (0, 1), gamma=0.9, ridge=1e-3, quadratic=True,
            normalize=True, clip_z=4.0, history_dim=4, inner_iters=4,
        )
        fq.fit(rows)
        q_idle = fq.q_values(
            State(np.asarray([0.0, 5.0])), history=np.asarray([0.0, 0.0, 0.0, 0.0]),
        )
        q_act = fq.q_values(
            State(np.asarray([0.0, 5.0])), history=np.asarray([0.0, 0.0, 1.0, 0.0]),
        )
        self.assertGreater(float(np.max(q_act)), float(np.max(q_idle)))
        q_ood_a = fq.q_values(State(np.asarray([0.0, 100.0])))
        q_ood_b = fq.q_values(State(np.asarray([0.0, 10_000.0])))
        np.testing.assert_allclose(q_ood_a, q_ood_b, atol=1e-9)

    def test_nonlinear_termination_detects_both_sides_and_planner_horizon(self):
        rows = []
        for idx, x_val in enumerate(np.linspace(-1.0, 1.0, 41)):
            pain = 1.0 if abs(x_val) > 0.7 else 0.0
            rows.append(StateTransition(
                State(np.asarray([x_val])),
                0,
                State(np.asarray([x_val])),
                Signal(dopamine=1.0 - pain, pain=pain, done=pain > 0.5),
                episode=idx,
                step=0,
            ))
        term = TerminationModel(1, (0,), horizons=(1, 4), nonlinear=True, positive_weight=10.0)
        term.fit(rows)
        low = term.predict(State(np.asarray([-0.95])), 0)[1]["pain"]
        mid = term.predict(State(np.asarray([0.0])), 0)[1]["pain"]
        high = term.predict(State(np.asarray([0.95])), 0)[1]["pain"]
        self.assertGreater(low, mid + 0.3)
        self.assertGreater(high, mid + 0.3)

        class _MultiTerm:
            def predict(self, _state, action):
                return {
                    1: {"done": 0.0, "pain": 0.0, "goal": 0.0},
                    4: {"done": 0.0, "pain": 1.0 if int(action) == 0 else 0.0, "goal": 0.0},
                }

        class _World:
            def predict(self, state, _action, _history):
                return state

        class _Val:
            def q_values(self, _state):
                return np.asarray([1.0, 1.0])

        planner = RiskAwareQPlanner(
            horizon=4, blend=1.0, veto_threshold=0.5, termination=_MultiTerm(),
        )
        plan = planner.plan(
            State(np.zeros(1)), _World(), _Val(), ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)

    def test_forest_value_captures_two_sided_conjunctive_pain_and_drops_drift(self):
        rng = np.random.RandomState(3)
        rows = []
        for ep in range(12):
            for step in range(25):
                x = float(rng.uniform(-1.0, 1.0))
                gate = float(rng.uniform(-1.0, 1.0))
                clock = float(step)
                pain = 1.0 if (abs(x) < 0.25 and abs(gate) > 0.6) else 0.0
                rows.append(StateTransition(
                    State(np.asarray([x, gate, clock])),
                    0,
                    State(np.asarray([x, gate, clock])),
                    Signal(dopamine=1.0 - pain, pain=pain, done=pain > 0.5),
                    episode=ep,
                    step=step,
                ))
        field = LocalForestValue(n_trees=12, max_depth=6, min_leaf=2, seed=0)
        field.fit(rows)
        self.assertEqual(field.keep_cols, [0, 1])
        p_danger, _ = field.predict_batch(np.asarray([[0.0, 0.85, 500.0], [0.0, -0.85, 500.0]]))
        p_safe, _ = field.predict_batch(np.asarray([[0.7, 0.85, 500.0], [0.0, 0.1, 500.0]]))
        self.assertGreater(float(p_danger.min()), 0.5)
        self.assertLess(float(p_safe.max()), 0.2)

    def test_ridge_world_robust_mad_rejects_discontinuous_jumps(self):
        rng = np.random.RandomState(4)
        rows = []
        for idx in range(100):
            x = rng.normal(0.0, 1.0, size=2)
            act = idx % 2
            nxt = np.asarray([0.8 * x[0] + 0.2 * float(act), -0.5 * x[1]])
            if idx % 20 == 0:
                nxt[0] += 50.0  # 5% discontinuous jump outlier
            rows.append(StateTransition(State(x), act, State(nxt), Signal(dopamine=1.0), 0, idx))

        plain = RidgeWorldModel(2, (0, 1), ridge=1e-6, robust_mad=0.0)
        plain.fit(rows)
        robust = RidgeWorldModel(2, (0, 1), ridge=1e-6, robust_mad=8.0)
        robust.fit(rows)

        probe_x = np.asarray([1.0, -2.0])
        true_y = np.asarray([0.8 * 1.0 + 0.2, 1.0])
        err_plain = float(np.max(np.abs(plain.predict(State(probe_x), 1, np.zeros(0)).as_array() - true_y)))
        err_robust = float(np.max(np.abs(robust.predict(State(probe_x), 1, np.zeros(0)).as_array() - true_y)))
        self.assertGreater(err_plain, 0.5)
        self.assertLess(err_robust, 1e-4)

    def test_forest_value_ridge_risk_head(self):
        rows = []
        for episode in range(8):
            for step in range(8):
                is_terminal = step == 7
                rows.append(StateTransition(
                    State(np.asarray([float(step), 0.0])),
                    0,
                    State(np.asarray([float(step + 1), 0.0])),
                    Signal(
                        dopamine=0.0 if is_terminal else 1.0,
                        pain=1.0 if is_terminal else 0.0,
                        done=is_terminal,
                    ),
                    episode=episode,
                    step=step,
                ))
        for model in ("linear", "quadratic"):
            field = LocalForestValue(
                n_trees=8, max_depth=4, drop_drift=False,
                use_boundary_rules=False, risk_model=model,
                risk_ridge=1e-4, seed=0,
            )
            field.fit(rows)
            pains, _ = field.predict_batch(
                np.asarray([[1.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
            )
            self.assertGreater(float(pains[1]), float(pains[0]))
            self.assertGreaterEqual(float(pains[2]), float(pains[1]))
            self.assertEqual(field._pain_packed, None)

    def test_forest_value_predictions_match_across_risk_models(self):
        rows = []
        for episode in range(8):
            for step in range(8):
                is_terminal = step == 7
                rows.append(StateTransition(
                    State(np.asarray([float(step), 0.0])),
                    0,
                    State(np.asarray([float(step + 1), 0.0])),
                    Signal(
                        dopamine=0.0 if is_terminal else 1.0,
                        pain=1.0 if is_terminal else 0.0,
                        done=is_terminal,
                    ),
                    episode=episode,
                    step=step,
                ))
        states = np.asarray([[1.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
        values = {}
        for model in ("forest", "linear", "quadratic"):
            field = LocalForestValue(
                n_trees=8, max_depth=4, drop_drift=False,
                use_boundary_rules=False, risk_model=model,
                risk_ridge=1e-4, seed=0,
            )
            field.fit(rows)
            _, predicted = field.predict_batch(states)
            values[model] = predicted
        np.testing.assert_allclose(values["linear"], values["forest"])
        np.testing.assert_allclose(values["quadratic"], values["forest"])

    def test_forest_value_gamma_extends_target_horizon(self):
        rows = []
        for episode in range(4):
            for step in range(20):
                rows.append(StateTransition(
                    State(np.asarray([float(step)])),
                    0,
                    State(np.asarray([float(step + 1)])),
                    Signal(dopamine=1.0, pain=0.0, done=step == 19),
                    episode=episode,
                    step=step,
                ))
        states = np.asarray([[1.0]])
        long_field = LocalForestValue(
            n_trees=24, max_depth=5, min_leaf=1, drop_drift=False,
            use_boundary_rules=False, value_gamma=1.0, seed=0,
        )
        long_field.fit(rows)
        short_field = LocalForestValue(
            n_trees=24, max_depth=5, min_leaf=1, drop_drift=False,
            use_boundary_rules=False, value_gamma=0.5, seed=0,
        )
        short_field.fit(rows)
        long_value = float(long_field.predict_batch(states)[1][0])
        short_value = float(short_field.predict_batch(states)[1][0])
        self.assertEqual(long_field.value_gamma, 1.0)
        self.assertEqual(short_field.value_gamma, 0.5)
        self.assertGreater(long_value - short_value, 10.0)

    def test_forest_value_ridge_risk_has_target_bias(self):
        rows = []
        for episode in range(4):
            rows.append(StateTransition(
                State(np.asarray([float(episode)])),
                0,
                State(np.asarray([float(episode + 1)])),
                Signal(dopamine=0.0, pain=0.5, done=True),
                episode=episode,
                step=0,
            ))
        for model in ("linear", "quadratic"):
            field = LocalForestValue(
                n_trees=8, max_depth=4, drop_drift=False,
                use_boundary_rules=False, risk_model=model,
                risk_ridge=1e-6, seed=0,
            )
            field.fit(rows)
            self.assertAlmostEqual(field._risk_bias, 0.5, places=6)
            pains, _ = field.predict_batch(np.asarray([[2.5]]))
            self.assertAlmostEqual(float(pains[0]), 0.5, places=2)

    def test_ridge_risk_reports_effective_target(self):
        ridge = LocalForestValue(
            risk_model="linear", risk_target="horizon",
        )
        self.assertEqual(ridge.effective_risk_target, "discounted_pain")
        forest = LocalForestValue(
            risk_model="forest", risk_target="horizon",
        )
        self.assertEqual(forest.effective_risk_target, "horizon")
        with self.assertRaises(ValueError):
            LocalForestValue(risk_model="linear", risk_ridge=-1.0)
        with self.assertRaises(ValueError):
            LocalForestValue(risk_model="linear", risk_ridge=0.0)
        zero_gamma = LocalForestValue(gamma=0.0)
        self.assertEqual(zero_gamma.value_gamma, 0.0)

    def test_forest_risk_keeps_pain_forest_when_rules_exist(self):
        rows = []
        for episode in range(8):
            for step in range(8):
                is_terminal = step == 7
                rows.append(StateTransition(
                    State(np.asarray([float(step)])),
                    0,
                    State(np.asarray([float(step + 1)])),
                    Signal(
                        dopamine=0.0 if is_terminal else 1.0,
                        pain=1.0 if is_terminal else 0.0,
                        done=is_terminal,
                    ),
                    episode=episode,
                    step=step,
                ))
        field = LocalForestValue(
            n_trees=8, max_depth=4, drop_drift=False,
            use_boundary_rules=True, risk_target="horizon",
            pain_horizon=1, seed=0,
        )
        field.fit(rows)
        self.assertIsNotNone(field._pain_packed)
        # Force a rule that cannot fire, so the prediction must come from the
        # learned forest rather than from a silent rules-only zero.
        field._boundary_rules.rules_ = [BoundaryRule(
            (BoundaryLiteral(0, False, ">", 100.0),), 0, 0, 0,
        )]
        pains, _ = field.predict_batch(np.asarray([[8.0]]))
        self.assertGreater(float(pains[0]), 0.01)

    def test_boundary_rule_thresholds_are_capped(self):
        rule_set = BoundaryRuleSet(max_thresholds=8)
        values = np.linspace(0.0, 1.0, 500)
        labels = (np.arange(500) % 2).astype(float)
        thresholds = rule_set._thresholds(values, labels)
        self.assertLessEqual(len(thresholds), 8)

    def test_drift_detection_drops_decreasing_channels(self):
        rows = []
        for episode in range(4):
            for step in range(8):
                rows.append(StateTransition(
                    State(np.asarray([float(step % 2), float(20 - step)])),
                    0,
                    State(np.asarray([
                        float((step + 1) % 2), float(19 - step),
                    ])),
                    Signal(
                        dopamine=1.0,
                        pain=1.0 if step == 7 else 0.0,
                        done=step == 7,
                    ),
                    episode=episode,
                    step=step,
                ))
        field = LocalForestValue(
            n_trees=8, max_depth=4, drop_drift=True,
            drop_decreasing_drift=True, seed=0,
        )
        field.fit(rows)
        self.assertNotIn(1, field.keep_cols)

    def test_forest_value_td_risk_bootstraps_next_state(self):
        rows = []
        for episode in range(8):
            rows.append(StateTransition(
                State(np.asarray([0.0])),
                0,
                State(np.asarray([1.0])),
                Signal(dopamine=0.0, pain=0.0, done=False),
                episode=episode,
                step=0,
            ))
            rows.append(StateTransition(
                State(np.asarray([1.0])),
                0,
                State(np.asarray([2.0])),
                Signal(dopamine=0.0, pain=1.0, done=True),
                episode=episode,
                step=1,
            ))
        field = LocalForestValue(
            n_trees=16, max_depth=4, min_leaf=1, drop_drift=False,
            use_boundary_rules=False, risk_target="td",
            td_iters=8, td_damping=1.0, pain_gamma=1.0, seed=0,
        )
        field.fit(rows)
        pains, _ = field.predict_batch(np.asarray([[1.0], [2.0]]))
        self.assertGreater(float(pains[0]), 0.5)
        self.assertGreater(float(pains[1]), 0.5)

    def test_drift_detection_keeps_episode_varying_decreasing_channel(self):
        rows = []
        for episode in range(4):
            for step in range(8):
                offset = float(episode) * 0.5
                rows.append(StateTransition(
                    State(np.asarray([
                        float(step % 2), offset - 0.01 * step,
                    ])),
                    0,
                    State(np.asarray([
                        float((step + 1) % 2), offset - 0.01 * (step + 1),
                    ])),
                    Signal(
                        dopamine=1.0,
                        pain=1.0 if step == 7 else 0.0,
                        done=step == 7,
                    ),
                    episode=episode,
                    step=step,
                ))
        field = LocalForestValue(
            n_trees=8, max_depth=4, drop_drift=True, seed=0,
        )
        field.fit(rows)
        self.assertIn(1, field.keep_cols)

    def test_boundary_rule_predict_use_tracking_is_optional(self):
        rule_set = BoundaryRuleSet(margin_fraction=0.0)
        safe = np.zeros((50, 1))
        unsafe = np.ones((5, 1))
        rule_set.fit(
            np.vstack([safe, unsafe]),
            np.concatenate([np.zeros(50), np.ones(5)]),
        )
        self.assertGreaterEqual(len(rule_set.rules_), 1)
        before = dict(rule_set._rule_uses)
        rule_set.predict(unsafe, track_uses=False)
        self.assertEqual(before, rule_set._rule_uses)
        rule_set.predict(unsafe, track_uses=True)
        self.assertNotEqual(before, rule_set._rule_uses)

    def test_forest_value_read_only_does_not_track_rule_uses(self):
        rows = []
        for episode in range(8):
            for step in range(8):
                terminal = step == 7
                rows.append(StateTransition(
                    State(np.asarray([float(step)])),
                    0,
                    State(np.asarray([float(step + 1)])),
                    Signal(
                        dopamine=0.0 if terminal else 1.0,
                        pain=1.0 if terminal else 0.0,
                        done=terminal,
                    ),
                    episode=episode,
                    step=step,
                ))
        field = LocalForestValue(
            n_trees=8, max_depth=4, drop_drift=False,
            use_boundary_rules=True, risk_target="horizon", seed=0,
        )
        field.fit(rows)
        self.assertGreaterEqual(len(field._boundary_rules.rules_), 1)
        before = dict(field._boundary_rules._rule_uses)
        field.read_only = True
        field.predict_batch(np.asarray([[8.0]]))
        self.assertEqual(before, field._boundary_rules._rule_uses)
        field.read_only = False
        field.predict_batch(np.asarray([[8.0]]))
        self.assertNotEqual(before, field._boundary_rules._rule_uses)

    def test_td_value_truncated_mode_changes_last_row_bootstrap(self):
        rows = [
            StateTransition(
                state=State([0.0]), action=0, next_state=State([1.0]),
                signal=Signal(dopamine=1.0, pain=1.0, done=True), episode=0, step=0,
            ),
            StateTransition(
                state=State([0.0]), action=0, next_state=State([1.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=0,
            ),
            StateTransition(
                state=State([1.0]), action=0, next_state=State([2.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=1,
            ),
            StateTransition(
                state=State([2.0]), action=0, next_state=State([3.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=2,
            ),
            StateTransition(
                state=State([3.0]), action=0, next_state=State([3.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=3,
            ),
        ]
        values = {}
        for mode in ("bootstrap", "mc"):
            field = LocalForestValue(
                n_trees=8, max_depth=3, min_leaf=1, gamma=0.9,
                value_target="td", value_td_iters=6, value_td_damping=0.5,
                value_td_truncated=mode, drop_drift=False, seed=0,
            )
            field.fit(rows)
            _, predicted = field.predict_batch(np.asarray([[3.0]]))
            values[mode] = float(predicted[0])
        self.assertGreater(values["bootstrap"], values["mc"] + 0.5)
        self.assertLess(values["mc"], 2.5)

    def test_td_residual_normalizes_bellman_error(self):
        from core.arch.loop import _td_residual

        class FakeValue:
            def predict_batch(self, states):
                return (
                    np.zeros(len(states)),
                    np.full(len(states), 10.0),
                )

        rows = [
            StateTransition(
                State(np.asarray([0.0])),
                0,
                State(np.asarray([1.0])),
                Signal(dopamine=1.0, pain=0.0, done=False),
                episode=0, step=0,
            ),
            StateTransition(
                State(np.asarray([1.0])),
                0,
                State(np.asarray([2.0])),
                Signal(dopamine=1.0, pain=0.0, done=False),
                episode=0, step=1,
            ),
            StateTransition(
                State(np.asarray([2.0])),
                0,
                State(np.asarray([3.0])),
                Signal(dopamine=1.0, pain=0.0, done=True),
                episode=0, step=2,
            ),
        ]
        residual = _td_residual(rows, FakeValue(), gamma=0.9)
        # targets: 1 + .9*10 = 10, 1 + .9*10 = 10, terminal 1
        # error = mean(|10-10|, |10-10|, |1-10|) = 3; denom = 10
        self.assertAlmostEqual(residual, 0.3, places=6)

    def test_adaptive_rounds_stop_conditions(self):
        base_config = dict(
            rounds=1, steps_per_round=20, max_episode_steps=5,
            horizon=3, seed=0, adaptive_rounds=True,
            min_rounds=2, max_rounds=6, value_residual_threshold=0.5,
        )

        def make_system():
            return build_search_system(
                lambda seed: LineWalk(length=5, seed=seed),
                SystemConfig(**base_config),
                beam_width=16,
            )

        system = make_system()
        system._value_residual = lambda training: 0.0
        history = system.run()
        self.assertEqual(len(history), 2)
        self.assertIn("value_residual", history[-1])

        # Plateau: constant residual stops after min_rounds + patience.
        system = make_system()
        system._value_residual = lambda training: 1e9
        history = system.run()
        self.assertEqual(len(history), 4)

        # Improving residual runs to max_rounds.
        system = make_system()
        counter = {"calls": 0}

        def shrinking_residual(_training):
            counter["calls"] += 1
            return 1e9 / counter["calls"]

        system._value_residual = shrinking_residual
        history = system.run()
        self.assertEqual(len(history), 6)

    def test_forest_value_can_use_separate_value_capacity(self):
        field = LocalForestValue(
            n_trees=12, max_depth=4, value_trees=20, value_depth=6,
        )
        self.assertEqual(field.n_trees, 12)
        self.assertEqual(field.max_depth, 4)
        self.assertEqual(field.value_trees, 20)
        self.assertEqual(field.value_depth, 6)
        default = LocalForestValue(n_trees=12, max_depth=4)
        self.assertEqual(default.value_trees, 12)
        self.assertEqual(default.value_depth, 4)

    def test_forest_value_quadratic_features_expand_design(self):
        field = LocalForestValue(
            augment_abs=False, augment_quadratic=True,
        )
        expanded = field._expand(np.asarray([[1.0, 2.0], [3.0, 4.0]]))
        self.assertEqual(expanded.shape, (2, 5))
        np.testing.assert_allclose(
            expanded,
            np.asarray([
                [1.0, 2.0, 1.0, 4.0, 2.0],
                [3.0, 4.0, 9.0, 16.0, 12.0],
            ]),
        )

    def test_forest_value_discounted_terminal_pain_risk(self):
        rows = []
        for ep in range(8):
            for step in range(8):
                is_terminal = step == 7
                state = State(np.asarray([float(step), 0.0]))
                nxt = State(np.asarray([float(step + 1), 0.0]))
                signal = Signal(
                    dopamine=0.0 if is_terminal else 1.0,
                    pain=1.0 if is_terminal else 0.0,
                    done=is_terminal,
                )
                rows.append(StateTransition(
                    state, 0, nxt, signal, episode=ep, step=step,
                ))
        field = LocalForestValue(
            n_trees=16, max_depth=4, min_leaf=2, drop_drift=False,
            pain_gamma=0.9, precursor_weight=0.0,
            risk_target="discounted_pain", seed=0,
        )
        field.fit(rows)
        self.assertIsNone(field._boundary_rules)
        pains, _ = field.predict_batch(
            np.asarray([[1.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
        )
        self.assertGreater(float(pains[1]), float(pains[0]) + 0.1)
        self.assertGreater(float(pains[2]), float(pains[1]))

    def test_forest_value_td_risk_uses_successor_value(self):
        rows = []
        for ep in range(8):
            for step in range(8):
                is_terminal = step == 7
                state = State(np.asarray([float(step), 0.0]))
                nxt = State(np.asarray([float(step + 1), 0.0]))
                signal = Signal(
                    dopamine=0.0 if is_terminal else 1.0,
                    pain=1.0 if is_terminal else 0.0,
                    done=is_terminal,
                )
                rows.append(StateTransition(
                    state, 0, nxt, signal, episode=ep, step=step,
                ))
        field = LocalForestValue(
            n_trees=16, max_depth=4, min_leaf=2, drop_drift=False,
            pain_gamma=0.9, precursor_weight=0.0,
            risk_target="td", td_iters=8, seed=0,
        )
        field.fit(rows)
        self.assertIsNone(field._boundary_rules)
        pains, _ = field.predict_batch(
            np.asarray([[1.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
        )
        self.assertGreater(float(pains[1]), float(pains[0]) + 0.1)
        self.assertGreater(float(pains[2]), float(pains[1]))

    def test_forest_value_action_conditioned_td_risk(self):
        rows = []
        for ep in range(8):
            bad = ep % 2 == 0
            for step in range(8):
                is_terminal = step == 7
                action = (1 if bad else 0) if is_terminal else 0
                signal = Signal(
                    dopamine=0.0 if (is_terminal and bad) else 1.0,
                    pain=1.0 if (is_terminal and bad) else 0.0,
                    done=is_terminal,
                )
                rows.append(StateTransition(
                    State(np.asarray([float(step), 0.0])),
                    action,
                    State(np.asarray([float(step + 1), 0.0])),
                    signal,
                    episode=ep,
                    step=step,
                ))
        field = LocalForestValue(
            n_trees=16, max_depth=4, min_leaf=2, drop_drift=False,
            pain_gamma=0.9, precursor_weight=0.0,
            risk_target="td", td_iters=8, risk_action=True, seed=0,
        )
        field.fit(rows)
        q_risk = field.predict_risk_actions(np.asarray([[7.0, 0.0]]))
        self.assertEqual(q_risk.shape, (1, 2))
        self.assertGreater(float(q_risk[0, 1]), float(q_risk[0, 0]) + 0.1)
        pains, _ = field.predict_batch(np.asarray([[7.0, 0.0]]))
        self.assertAlmostEqual(float(pains[0]), float(q_risk[0, 0]), places=6)

    def test_forest_value_precursor_pain_creates_smooth_margin(self):
        rows = []
        for ep in range(6):
            for step in range(8):
                is_terminal = step == 7
                s = State(np.asarray([float(step)]))
                nxt = State(np.asarray([float(step + 1)]))
                sig = Signal(dopamine=0.0 if is_terminal else 1.0, pain=1.0 if is_terminal else 0.0, done=is_terminal)
                rows.append(StateTransition(s, 0, nxt, sig, episode=ep, step=step))
        field = LocalForestValue(
            n_trees=12, max_depth=4, min_leaf=2, drop_drift=False,
            pain_gamma=0.8, precursor_weight=0.35, seed=0,
        )
        field.fit(rows)
        pains, _ = field.predict_batch(np.asarray([[1.0], [7.0], [8.0]]))
        # Near-failure state (x=7.0, 1 step before pain at x=8.0) > distant safe state (x=1.0)
        self.assertGreater(float(pains[1]), float(pains[0]) + 0.1)
        self.assertGreater(float(pains[2]), float(pains[1]))

    def test_stage_bridge_cuts_stages_lifts_factor_and_settles_recurring(self):
        from core.arch import StageBridge, Transition

        rows = []
        for ep in range(8):
            good = ep % 2 == 0
            # Successful episodes actually complete the second crossing
            # before termination. Reset coordinates never witness a jump.
            stop = 8 if good else 7
            for step in range(stop + 1):
                x0 = float(step % 4)
                x1 = 1.0 if good else -1.0
                obs = np.asarray([x0, x1], dtype=float)
                nxt_x0 = 0.0 if (step % 4 == 3) else float((step % 4) + 1)
                nobs = np.asarray([nxt_x0, x1], dtype=float)
                is_cut = step % 4 == 3
                pain = 1.0 if (is_cut and not good and step == 7) else 0.0
                done = step == stop
                rows.append(Transition(
                    obs=obs,
                    action=1 if good else 0,
                    next_obs=nobs,
                    signal=Signal(dopamine=0.0 if pain > 0.5 else 1.0, pain=pain, done=done),
                    episode=ep,
                    step=step,
                ))
        bridge = StageBridge(
            min_separation=0.2, min_support=2, min_stage_confidence=0.0,
        )
        bridge.fit(rows)
        self.assertIn("jump_0", bridge.admitted)
        self.assertIsNotNone(bridge.memory)
        self.assertIsNotNone(bridge.demand)
        self.assertEqual(bridge.demand.factor_id, 1)
        self.assertTrue(bridge.demand.above)

        from core.arch.stage_feedback import FactorBelief
        bridge.belief = bridge.belief.replace_factors((
            FactorBelief(
                bridge.demand.stage_id, bridge.demand.factor_id,
                2, 2, 2, 1.0,
            ),
        ))
        bridge._route_beliefs[bridge.return_key()] = bridge.belief
        bonus = bridge.stage_bonus(np.asarray([[0.0, 1.5], [0.0, -1.5]]))
        self.assertGreater(float(bonus[0]), float(bonus[1]))

        bridge.begin_episode()
        bridge.record_decision(
            np.asarray([0.0, -0.5]), 1,
            {0: np.asarray([1.0, -1.5]), 1: np.asarray([1.0, 1.5])},
        )
        # First cut settles and re-opens without clearing demand
        bridge.observe_step(
            np.asarray([3.0, 1.0]), np.asarray([0.0, 1.0]), Signal(dopamine=1.0), False,
        )
        self.assertEqual(bridge.settlements, 1)
        self.assertIsNotNone(bridge.demand)
        # Re-open the default passage demand and record the next decision;
        # the real loop calls record_decision before every observe_step.
        bridge.begin_episode()
        bridge.record_decision(
            np.asarray([3.0, -1.0]), 1,
            {0: np.asarray([0.0, -1.0]), 1: np.asarray([0.0, 1.0])},
        )
        bridge.observe_step(
            np.asarray([3.0, -1.0]), np.asarray([0.0, 1.0]), Signal(dopamine=1.0), False,
        )
        self.assertEqual(bridge.settlements, 2)

    def test_stage_bridge_does_not_credit_a_different_admitted_cut(self):
        from core.arch.stage_bridge import ActiveStageDemand, StageBridge
        from core.arch.stage_demand import (
            DemandTrace,
            PredictedSuccessor,
            StageLedger,
            WiredFactor,
        )

        stage_id = 10
        demand = ActiveStageDemand(
            stage_id=stage_id, stage_signal="jump_0",
            factor_id=0, threshold=0.5, above=True,
            stage_value=1.0, confidence=1.0,
            ledger=StageLedger((), (), ()),
        )
        bridge = StageBridge()
        bridge._obs_dim = 2
        bridge._ext_dim = 2
        bridge.admitted = {"jump_0": 1.0, "jump_1": 1.0}
        bridge._jump_thresholds = np.asarray([0.5, 0.5])
        bridge.demand = demand
        bridge._planned_route = bridge.return_key()
        bridge._last_trace = DemandTrace(
            stage_id=stage_id, stage_value=1.0, required_factors=(),
            successors=(PredictedSuccessor(0, (0,), 1.0),),
            wired=(WiredFactor(0, 0, stage_id),),
            unmet_factors=(), unknown_factors=(), scores=(), next_queries=(),
        )
        bridge._last_action = 0
        bridge._pending_return = 1.0
        bridge._pending_nodes = []

        bridge._default_demand = demand
        first_trace = bridge._last_trace
        # jump_1 fires, but the demand asked for jump_0.  This is a boundary
        # away from the demanded stage, not a successful arrival.
        bridge.observe_step(
            np.asarray([1.0, 0.0]), np.asarray([1.0, 1.0]),
            Signal(dopamine=1.0), False,
        )
        self.assertEqual(bridge.settlements, 0)
        self.assertEqual(bridge.belief.value_of(stage_id), 0.0)
        self.assertIsNone(bridge.belief.factor_of(stage_id, 0))

        # A fresh decision is required after a cut. Never reuse the old action.
        self.assertIsNone(bridge._last_trace)
        bridge._planned_route = bridge.return_key()
        bridge._last_trace = first_trace
        bridge._pending_return = 1.0
        bridge._pending_nodes = []
        bridge.observe_step(
            np.asarray([0.0, 0.0]), np.asarray([1.0, 0.0]),
            Signal(dopamine=1.0), False,
        )
        self.assertEqual(bridge.settlements, 1)
        self.assertGreater(bridge.belief.value_of(stage_id), 0.0)
        self.assertEqual(bridge.goal_hits, 1)
        self.assertEqual(bridge.goal_censored, 1)

    def test_stage_bridge_and_planner_diagnostics_keys(self):
        from core.arch.stage_bridge import StageBridge

        bridge_report = StageBridge().diagnostics()
        for key in (
            "n_admitted", "n_stage_edges", "n_factors",
            "n_validated_factors", "stage_arrival_precision",
            "value_mae", "settlements",
        ):
            self.assertIn(key, bridge_report)
        planner_report = SequenceSearchPlanner().diagnostics()
        for key in (
            "stage_decisions", "stage_changes", "stage_change_rate",
            "tie_break_changes", "veto_changes",
        ):
            self.assertIn(key, planner_report)

    def test_stage_bridge_refit_does_not_overwrite_settled_stage_value(self):
        from core.arch.stage_bridge import StageBridge
        from core.arch.stage_feedback import StageBelief

        bridge = StageBridge()
        bridge._seed_stage(10, 1.0, 3)
        self.assertEqual(bridge.belief.value_of(10), 1.0)
        bridge.belief = bridge.belief.replace_stage(StageBelief(10, 7.0, 4))
        bridge._seed_stage(10, 1.0, 3)
        self.assertEqual(bridge.belief.value_of(10), 7.0)
        bridge._seed_stage(11, 2.0, 0)
        self.assertEqual(bridge.belief.value_of(11), 2.0)

    def test_stage_bonus_requires_settled_positive_factor(self):
        from core.arch.stage_bridge import ActiveStageDemand, StageBridge
        from core.arch.stage_demand import StageLedger
        from core.arch.stage_feedback import (
            FactorBelief,
            StageBelief,
            WiringBelief,
        )

        stage_id = 10
        bridge = StageBridge(min_factor_support=2, min_stage_confidence=0.5)
        bridge._obs_dim = 1
        bridge._ext_dim = 1
        bridge.demand = ActiveStageDemand(
            stage_id=stage_id, stage_signal="jump_0",
            factor_id=0, threshold=0.5, above=True,
            stage_value=3.0, confidence=0.9,
            ledger=StageLedger((), (), ()),
        )
        states = np.asarray([[1.0], [0.0]])
        self.assertTrue(np.all(bridge.stage_bonus(states) == 0.0))

        bridge.belief = WiringBelief(
            (StageBelief(stage_id, 3.0, 2),),
            (FactorBelief(stage_id, 0, 1, 1, 1, 1.0),),
        )
        self.assertTrue(np.all(bridge.stage_bonus(states) == 0.0))

        bridge.belief = WiringBelief(
            (StageBelief(stage_id, 3.0, 2),),
            (FactorBelief(stage_id, 0, 2, 2, 2, 1.0),),
        )
        bonus = bridge.stage_bonus(states)
        self.assertGreater(float(bonus[0]), 0.0)
        self.assertEqual(float(bonus[1]), 0.0)

        bridge.belief = WiringBelief(
            (StageBelief(stage_id, 3.0, 2),),
            (FactorBelief(stage_id, 0, 2, 2, 2, -1.0),),
        )
        self.assertTrue(np.all(bridge.stage_bonus(states) == 0.0))

        bridge.demand = ActiveStageDemand(
            stage_id=stage_id, stage_signal="jump_0",
            factor_id=0, threshold=0.5, above=True,
            stage_value=3.0, confidence=0.2,
            ledger=StageLedger((), (), ()),
        )
        bridge.belief = WiringBelief(
            (StageBelief(stage_id, 3.0, 2),),
            (FactorBelief(stage_id, 0, 2, 2, 2, 1.0),),
        )
        self.assertTrue(np.all(bridge.stage_bonus(states) == 0.0))

        # Credit for another factor or another stage must not leak into
        # the current demand.
        bridge.demand = ActiveStageDemand(
            stage_id=stage_id, stage_signal="jump_0",
            factor_id=0, threshold=0.5, above=True,
            stage_value=3.0, confidence=0.9,
            ledger=StageLedger((), (), ()),
        )
        bridge.belief = WiringBelief(
            (StageBelief(stage_id, 3.0, 2),),
            (FactorBelief(stage_id, 1, 2, 2, 2, 1.0),),
        )
        self.assertTrue(np.all(bridge.stage_bonus(states) == 0.0))

    def test_sequence_planner_stage_tie_break_requires_local_near_tie(self):
        planner = SequenceSearchPlanner(
            stage_tie_break=True, stage_tie_margin=0.2,
        )
        first = np.asarray([0, 1], dtype=int)
        actions = (0, 1)

        near = planner._tie_break_choice(
            np.asarray([0.10, 0.15]), np.asarray([0.0, 1.0]),
            first, actions,
        )
        self.assertEqual(near, 1)

        flat = planner._tie_break_choice(
            np.asarray([0.10, 0.10]), np.asarray([0.0, 1.0]),
            first, actions,
        )
        self.assertEqual(flat, 0)

        clear = planner._tie_break_choice(
            np.asarray([0.10, 0.50]), np.asarray([1.0, 0.0]),
            first, actions,
        )
        self.assertEqual(clear, 0)

        clear_other = planner._tie_break_choice(
            np.asarray([0.10, 0.50]), np.asarray([0.0, 1.0]),
            first, actions,
        )
        self.assertEqual(clear_other, 0)

    def test_stage_veto_prunes_with_local_cost(self):
        from types import SimpleNamespace

        class _World:
            history_dim = 0

            def predict_batch(self, states, actions, histories):
                return np.asarray(states, dtype=float)

        class _Value:
            def predict_batch(self, states):
                size = len(states)
                return np.zeros(size, dtype=float), np.zeros(size, dtype=float)

        bridge = SimpleNamespace(
            demand=SimpleNamespace(stage_signal="pass"),
            stage_bonus=lambda states: np.arange(len(states), dtype=float),
            record_decision=lambda *args, **kwargs: None,
        )

        def captured_costs(veto):
            planner = SequenceSearchPlanner(
                horizon=1, step_stride=1, beam_width=2,
                risk_weight=0.0, value_weight=0.0,
                stage_bridge=bridge, stage_bonus_weight=1.0,
                stage_veto=veto,
            )
            costs = []
            original = planner._prune_indices

            def capture(cost, first_action, actions):
                costs.append(np.asarray(cost, dtype=float).copy())
                return original(cost, first_action, actions)

            planner._prune_indices = capture
            planner.plan(
                State(np.asarray([0.0])), _World(), _Value(), None,
                (0, 1), np.zeros(0, dtype=float),
            )
            return costs[0]

        self.assertTrue(np.allclose(captured_costs(True), 0.0))
        self.assertFalse(np.allclose(captured_costs(False), 0.0))

    def test_sequence_planner_stage_veto_keeps_local_holder(self):
        planner = SequenceSearchPlanner(stage_veto=True)
        first = np.asarray([0, 1], dtype=int)
        actions = (0, 1)

        replaced = planner._veto_choice(
            np.asarray([0.1, 0.5]), np.asarray([0.0, 1.0]),
            first, actions,
        )
        self.assertEqual(replaced, 1)

        kept = planner._veto_choice(
            np.asarray([0.1, 0.5]), np.asarray([1.0, 0.0]),
            first, actions,
        )
        self.assertEqual(kept, 0)

        no_holder = planner._veto_choice(
            np.asarray([0.1, 0.5]), np.asarray([0.0, 0.0]),
            first, actions,
        )
        self.assertEqual(no_holder, 0)

        local_holder = planner._veto_choice(
            np.asarray([0.5, 0.1]), np.asarray([0.0, 1.0]),
            first, actions,
        )
        self.assertEqual(local_holder, 1)

    def test_regime_factor_gate_maps_extended_column_to_base(self):
        from core.arch.stage_bridge import StageBridge

        bridge = StageBridge()
        bridge._obs_dim = 4
        self.assertFalse(bridge._regime_factor_allowed(5, {1}))
        self.assertTrue(bridge._regime_factor_allowed(4, {1}))

    def test_stage_bridge_persist_validated_demand_prioritizes_it(self):
        from core.arch.stage_bridge import ActiveStageDemand, StageBridge
        from core.arch.stage_demand import StageLedger
        from core.arch.stage_feedback import (
            FactorBelief,
            StageBelief,
            WiringBelief,
        )

        validated = ActiveStageDemand(
            stage_id=10, stage_signal="jump_0", factor_id=0,
            threshold=0.5, above=True, stage_value=2.0,
            confidence=0.9, ledger=StageLedger((), (), ()),
        )
        other = ActiveStageDemand(
            stage_id=11, stage_signal="jump_1", factor_id=1,
            threshold=0.5, above=True, stage_value=2.0,
            confidence=0.9, ledger=StageLedger((), (), ()),
        )
        bridge = StageBridge(persist_validated_demand=True)
        bridge._obs_dim = 2
        bridge._ext_dim = 2
        bridge.admitted = {"jump_0": 1.0}
        bridge._validated_demand = validated
        bridge._default_demand = other
        bridge.belief = WiringBelief(
            (StageBelief(10, 2.0, 3),),
            (FactorBelief(10, 0, 3, 3, 3, 1.0),),
        )
        bridge.begin_episode()
        self.assertIs(bridge.demand, validated)

        bridge.belief = WiringBelief()
        bridge.begin_episode()
        self.assertIs(bridge.demand, other)

        bridge.belief = WiringBelief(
            (StageBelief(10, 2.0, 3),),
            (FactorBelief(10, 0, 3, 3, 3, 1.0),),
        )
        bridge.demand = other
        self.assertTrue(bridge._restore_validated_demand())
        self.assertIs(bridge.demand, validated)
        bridge.belief = WiringBelief()
        self.assertFalse(bridge._restore_validated_demand())

    def test_stage_bridge_remembers_positive_settlement_demand(self):
        from core.arch.stage_bridge import ActiveStageDemand, StageBridge
        from core.arch.stage_demand import (
            DemandTrace,
            PredictedSuccessor,
            StageLedger,
            WiredFactor,
        )
        from core.arch.stage_feedback import (
            FactorBelief,
            StageBelief,
            WiringBelief,
        )

        demand = ActiveStageDemand(
            stage_id=10, stage_signal="jump_0", factor_id=0,
            threshold=0.5, above=True, stage_value=2.0,
            confidence=0.9, ledger=StageLedger((), (), ()),
        )
        bridge = StageBridge(persist_validated_demand=True, min_factor_support=2)
        bridge._obs_dim = 2
        bridge._ext_dim = 2
        bridge.admitted = {"jump_0": 1.0}
        bridge._jump_thresholds = np.asarray([0.5, 0.5])
        bridge.demand = demand
        bridge.belief = WiringBelief(
            (StageBelief(10, 2.0, 1),),
            (FactorBelief(10, 0, 1, 1, 1, 0.5),),
        )
        bridge._planned_route = bridge.return_key()
        bridge._last_trace = DemandTrace(
            stage_id=10, stage_value=2.0, required_factors=(),
            successors=(PredictedSuccessor(0, (0,), 1.0),),
            wired=(WiredFactor(0, 0, 10),),
            unmet_factors=(), unknown_factors=(), scores=(), next_queries=(),
        )
        bridge._last_action = 0
        bridge._pending_return = 1.0
        bridge._pending_nodes = []
        bridge.observe_step(
            np.asarray([0.0, 0.0]), np.asarray([1.0, 0.0]),
            Signal(dopamine=1.0), False,
        )
        self.assertIs(bridge._validated_demand, demand)
        self.assertGreaterEqual(
            bridge.belief.factor_of(10, 0).support,
            bridge.min_factor_support,
        )

    def test_build_search_system_with_stage_search_smoke(self):
        flappy_sys = build_search_system(
            make_flappy_env(max_t=80, lag=1),
            SystemConfig(
                rounds=2, steps_per_round=120, max_episode_steps=80,
                horizon=5, gamma=0.98, seed=0, stage_search=True,
            ),
            beam_width=32,
        )
        self.assertIsNotNone(flappy_sys.stage_bridge)
        flappy_sys.stage_bridge._pending_return = 3.0
        flappy_sys.stage_bridge._pending_nodes = [1]
        flappy_sys._begin_stage_demand()
        self.assertEqual(flappy_sys.stage_bridge._pending_return, 0.0)
        self.assertEqual(flappy_sys.stage_bridge._pending_nodes, [])
        f_hist = flappy_sys.run()
        self.assertEqual(len(f_hist), 2)
        self.assertGreater(f_hist[-1]["mean_steps"], 0.0)

    def test_sequence_planner_preserves_delayed_branches_and_avoids_boundary(self):
        # Delayed 1D system (lag=2): x_{t+1} = x_t + (1 if a_{t-2} == 1 else -1)
        class _DelayedWorld:
            history_dim = 2

            def predict_batch(self, states, actions, histories):
                eff = histories[:, 1]
                nxt = states.copy()
                nxt[:, 0] = states[:, 0] + np.where(eff > 0.5, 1.0, -1.0)
                return nxt

        class _BoundaryValue:
            def predict_batch(self, states):
                pain = np.where(states[:, 0] < -2.5, 1.0, 0.0)
                val = np.ones(len(states), dtype=float)
                return pain, val

        planner = SequenceSearchPlanner(
            horizon=4, step_stride=1, beam_width=4, max_history=2, risk_weight=100.0,
        )
        # At x=-1.0 with idle history, action=0 hits -1 -> -2 -> -3 (pain!) at step 3.
        # Only action=1 raises x back above -2.5 after lag=2.
        plan = planner.plan(
            State(np.asarray([-1.0])),
            _DelayedWorld(),
            _BoundaryValue(),
            ScalarObjective(0.98),
            (0, 1),
            np.asarray([0.0, 0.0]),
        )
        self.assertEqual(plan.first_action, 1)

    def test_planner_risk_and_value_aggregation_options(self):
        with self.assertRaises(ValueError):
            SequenceSearchPlanner(risk_stat="bad")
        with self.assertRaises(ValueError):
            SequenceSearchPlanner(value_aggregation="bad")
        planner = SequenceSearchPlanner(
            risk_stat="sum", value_aggregation="terminal", value_gamma=1.0,
        )
        self.assertEqual(planner.risk_stat, "sum")
        self.assertEqual(planner.value_aggregation, "terminal")
        self.assertEqual(planner.value_gamma, 1.0)

    def test_build_search_system_smoke_linewalk_and_flappy(self):
        lw = build_search_system(
            lambda seed: LineWalk(length=5, seed=seed),
            SystemConfig(rounds=2, steps_per_round=40, max_episode_steps=10, horizon=4, seed=0),
            step_stride=1,
            beam_width=16,
        )
        hist = lw.run()
        self.assertEqual(len(hist), 2)

        flappy_sys = build_search_system(
            make_flappy_env(max_t=80, lag=1),
            SystemConfig(
                rounds=2, steps_per_round=100, max_episode_steps=80,
                horizon=5, gamma=0.98, seed=0,
            ),
            beam_width=32,
        )
        f_hist = flappy_sys.run()
        self.assertEqual(len(f_hist), 2)
        self.assertGreater(f_hist[-1]["mean_steps"], 0.0)

    def test_boundary_rule_set_falsifies_and_locks_universal_rules(self):
        from core.arch import BoundaryRuleSet

        rng = np.random.RandomState(7)
        # Round 1: incomplete safe coverage near f0 < 0.1 might allow a 1-literal rule
        X1 = rng.uniform(-1.0, 1.0, size=(200, 3))
        # Ensure safe states in round 1 stay away from |f0| < 0.1 so f0 rule can initially overgeneralize
        X1 = X1[~((np.abs(X1[:, 0]) < 0.1) & (np.abs(X1[:, 1]) <= 0.3))]
        pos = np.asarray([
            [0.02, 0.5, 0.1],
            [-0.03, -0.6, -0.2],
            [0.01, 0.45, 0.3],
            [-0.02, -0.55, -0.1],
        ])
        X_r1 = np.vstack([X1, pos])
        y_r1 = np.concatenate([np.zeros(len(X1)), np.ones(len(pos))])

        rs = BoundaryRuleSet(margin_fraction=0.12)
        rs.fit(X_r1, y_r1)
        self.assertTrue(len(rs.rules_) >= 1)

        # Round 2: counterexamples at |f0| < 0.1 and |f1| <= 0.25 falsify broad rule -> 2-literal conjunctive rule
        safe_ce = np.asarray([
            [0.02, 0.1, 0.5],
            [-0.03, -0.15, -0.5],
            [0.04, 0.2, 0.0],
            [-0.01, -0.2, 0.2],
        ])
        X_r2 = np.vstack([X_r1, safe_ce])
        y_r2 = np.concatenate([y_r1, np.zeros(len(safe_ce))])
        rs.fit(X_r2, y_r2)
        self.assertTrue(all(r.negatives == 0 for r in rs.rules_))
        preds_pos = rs.predict(pos)
        preds_ce = rs.predict(safe_ce)
        self.assertTrue(np.all(preds_pos >= 0.99))
        self.assertTrue(np.all(preds_ce < 0.5))

    def test_sequence_planner_single_step_branches_when_stride_gt_1(self):
        from core.arch import ScalarObjective, SequenceSearchPlanner, State

        # World: x_{t+1} = x_t + (1 if a==1 else -1); pain=1 at |x| != 0 after 2 steps
        class StepWorld:
            history_dim = 0
            def predict(self, st, action, history):
                dx = 1.0 if int(action) == 1 else -1.0
                return State(st.as_array() + np.asarray([dx]))

        class TargetZeroValue:
            def intensities(self, st):
                x = float(st.as_array()[0])
                # Only x==0 at step 2 is safe; x==-2 (0,0) and x==+2 (1,1) are painful
                pain = 1.0 if abs(x) >= 1.5 else 0.0
                return pain, -abs(x)

        planner = SequenceSearchPlanner(
            horizon=2, max_horizon=2, step_stride=2, chunk_size=2, beam_width=16, max_history=0,
        )
        # Start at x=0: [1,0] -> x=1 -> x=0 (safe); [0,0] -> x=-2 (pain); [1,1] -> x=+2 (pain)
        # With old action-locking step_stride=2, [1,0] was unreachable.
        plan = planner.plan(
            State(np.asarray([0.0])),
            StepWorld(),
            TargetZeroValue(),
            ScalarObjective(0.98),
            (0, 1),
            np.zeros(0),
        )
        self.assertLess(plan.components["max_pain"], 0.5)

    def test_stage_bridge_multistep_stage_search_selects_first_step_for_planner(self):
        from core.arch import StageBridge
        from core.arch.stage_bridge import StageMacroEdge

        bridge = StageBridge(stage_horizon=3, stage_beam_width=4, stage_chunk_size=2)
        bridge._obs_dim = 2
        bridge._default_demand = None
        # From "start": factor 1 gives immediate return 0.5 -> "deadend" (no further stage)
        # From "start": factor 0 gives 0.0 -> "mid", and from "mid": factor 1 gives 10.0 -> "goal"
        bridge._stage_edges = {
            "start": [
                StageMacroEdge("start", "deadend", factor_id=1, threshold=0.5, above=True, mean_return=0.5, success_prob=1.0, support=5),
                StageMacroEdge("start", "mid", factor_id=0, threshold=0.5, above=True, mean_return=0.0, success_prob=1.0, support=5),
            ],
            "mid": [
                StageMacroEdge("mid", "goal", factor_id=1, threshold=0.5, above=True, mean_return=10.0, success_prob=1.0, support=5),
            ],
        }
        # Multi-step stage search picks "start -> mid -> goal", committing 1st step factor_id=0
        d1 = bridge.plan_stage("start")
        self.assertIsNotNone(d1)
        self.assertEqual(d1.factor_id, 0)
        self.assertEqual(d1.stage_signal, "mid")
        # After reaching "mid", upper level replans and commits factor_id=1 -> "goal"
        d2 = bridge.plan_stage("mid")
        self.assertIsNotNone(d2)
        self.assertEqual(d2.factor_id, 1)
        self.assertEqual(d2.stage_signal, "goal")

    def test_regime_direction_follows_observed_return(self):
        from core.arch import Signal, StageBridge, Transition

        for sign in (1., -1.):
            rows = []
            for ep in range(80):
                xs = (-1.) ** ep * np.linspace(-1., 1., 16) ** 3
                good = xs[-1] * sign > 0
                for step, (x, y) in enumerate(zip(xs, xs[1:])):
                    done = step == 14
                    rows.append(Transition(
                        np.array([x]), ep % 2, np.array([y]),
                        Signal(float(good and done), float(not good and done), done),
                        ep, step,
                    ))
            bridge = StageBridge(min_separation=.01, min_support=2)
            bridge.fit(rows)
            demand = bridge.demand
            self.assertIsNotNone(demand)
            self.assertEqual(demand.stage_signal, "regime_enter" if sign > 0 else "regime_exit")
            bridge.record_decision(np.array([-sign]), 1, {1: np.array([sign])})
            self.assertEqual([w.factor_id for w in bridge._last_trace.wired], [demand.factor_id])
            self.assertGreater(demand.utility, 0.)
            np.testing.assert_array_equal(
                bridge.factor_satisfied(np.array([[sign], [-sign]])), [True, False])
            # A proposed direction still needs independent factor credit.
            np.testing.assert_array_equal(bridge.stage_bonus(np.array([[sign]])), [0.])

    def test_stage_bridge_admits_continuous_regime_view_without_jumps(self):
        from core.arch import StageBridge, Transition

        rows = []
        # Smooth continuous trajectories (no discontinuous jump!):
        # - safe episodes stay in [0.0, 0.2]
        # - recovery episodes cross >0.5 (regime_enter) then return (regime_exit)
        # - fail episodes cross >0.5 and end in pain
        for ep in range(24):
            kind = ep % 3
            if kind == 0:
                xs = [0.01 * i for i in range(25)]
                fail = False
            elif kind == 1:
                xs = [0.008 * i * i for i in range(10)] + [0.648 - 0.06 * i for i in range(12)]
                fail = False
            else:
                xs = [0.008 * i * i for i in range(11)]
                fail = True
            n_steps = len(xs) - 1
            for step in range(n_steps):
                x0, nx0 = xs[step], xs[step + 1]
                done = step == n_steps - 1
                pain = 1.0 if (fail and done) else 0.0
                dop = 0.0 if pain > 0.5 else (10.0 if (not fail and done) else 1.0)
                rows.append(Transition(
                    obs=np.asarray([x0, nx0 - x0]),
                    action=1 if fail else 0,
                    next_obs=np.asarray([nx0, nx0 - x0]),
                    signal=Signal(dopamine=dop, pain=pain, done=done),
                    episode=ep,
                    step=step,
                ))
        bridge = StageBridge(min_separation=0.1, min_support=2)
        bridge.fit(rows)
        self.assertTrue(len(bridge.admitted) >= 1)
        self.assertIsNotNone(bridge._regime_pred)
        if "regime_enter" in bridge.admitted:
            self.assertIsNotNone(bridge.demand)
            # The regime stage value follows the same bonus scale as the pass
            # stage; it is not pinned to the old hard floor of 20.
            self.assertLess(bridge.demand.stage_value, 20.0)
            bonus = bridge.stage_bonus(np.asarray([[0.1, 0.0], [0.75, 0.0]]))
            # A discovered motion boundary alone cannot authorize a bonus.
            np.testing.assert_array_equal(bonus, [0., 0.])

            no_regime = StageBridge(
                min_separation=0.1, min_support=2, use_regime=False,
            )
            no_regime.fit(rows)
            self.assertFalse(
                no_regime.demand is not None
                and no_regime.demand.stage_signal == "regime_exit"
            )

    def test_stage_bridge_min_cut_gap_refractory(self):
        from core.arch import StageBridge

        bridge = StageBridge(min_cut_gap=2)
        bridge.admitted = {"regime_enter": 1.0, "done": 1.0}
        self.assertEqual(
            bridge._gate_cut_signals(("regime_enter",), 0, None),
            ("regime_enter",),
        )
        self.assertEqual(
            bridge._gate_cut_signals(("regime_enter",), 1, 0),
            (),
        )
        self.assertEqual(
            bridge._gate_cut_signals(("regime_enter",), 2, 0),
            ("regime_enter",),
        )
        # Terminal signals are never suppressed by the cut refractory.
        self.assertEqual(
            bridge._gate_cut_signals(("done",), 1, 0),
            ("done",),
        )
        default = StageBridge()
        default.admitted = {"regime_enter": 1.0}
        self.assertEqual(
            default._gate_cut_signals(("regime_enter",), 1, 0),
            ("regime_enter",),
        )

    def test_stage_bridge_min_cut_gap_suppresses_online_cuts(self):
        from core.arch.stage_bridge import ActiveStageDemand, StageBridge
        from core.arch.stage_demand import (
            DemandTrace,
            PredictedSuccessor,
            StageLedger,
            WiredFactor,
        )

        stage_id = 11
        demand = ActiveStageDemand(
            stage_id=stage_id, stage_signal="jump_0",
            factor_id=0, threshold=0.5, above=True,
            stage_value=1.0, confidence=1.0,
            ledger=StageLedger((), (), ()),
        )
        trace = DemandTrace(
            stage_id=stage_id, stage_value=1.0, required_factors=(),
            successors=(PredictedSuccessor(0, (0,), 1.0),),
            wired=(WiredFactor(0, 0, stage_id),),
            unmet_factors=(), unknown_factors=(), scores=(), next_queries=(),
        )
        bridge = StageBridge(min_cut_gap=2)
        bridge._obs_dim = 2
        bridge._ext_dim = 2
        bridge.admitted = {"jump_0": 1.0}
        bridge._jump_thresholds = np.asarray([0.5, 0.5])
        bridge.demand = demand
        bridge._last_trace = trace
        bridge._last_action = 0
        bridge._pending_return = 1.0
        bridge._pending_nodes = []

        def fire():
            bridge.demand = demand
            bridge._planned_route = bridge.return_key()
            bridge._last_trace = trace
            bridge._pending_return = 1.0
            bridge._pending_nodes = []
            bridge.observe_step(
                np.asarray([0.0, 0.0]), np.asarray([1.0, 0.0]),
                Signal(dopamine=1.0), False,
            )

        fire()  # step 0 accepted
        self.assertEqual(bridge.settlements, 1)
        fire()  # step 1 suppressed
        self.assertEqual(bridge.settlements, 1)
        fire()  # step 2 accepted again
        self.assertEqual(bridge.settlements, 2)

    def test_td_risk_truncated_episode_ignores_zero_bootstrap(self):
        from core.arch import LocalForestValue, Signal, State, StateTransition

        # Episode 0: zero-state [0, 0] is painful.
        # Episode 1: safe region [5, 5] truncated at step 1 (done=False).
        rows = [
            StateTransition(
                state=State([0.0, 0.0]), action=0, next_state=State([0.0, 0.0]),
                signal=Signal(dopamine=0.0, pain=1.0, done=True), episode=0, step=0,
            ),
            StateTransition(
                state=State([5.0, 5.0]), action=0, next_state=State([5.1, 5.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=0,
            ),
            StateTransition(
                state=State([5.1, 5.0]), action=0, next_state=State([5.2, 5.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=1,
            ),
        ]
        val = LocalForestValue(
            n_trees=8, max_depth=3, min_leaf=1, risk_target="td",
            td_iters=4, pain_gamma=0.9, drop_drift=False, seed=0,
        )
        val.fit(rows)
        pains, _ = val.predict_batch(np.asarray([[5.2, 5.0]]))
        self.assertLess(float(pains[0]), 0.1)

    def test_planner_early_break_respects_risk_action_weight(self):
        from core.arch import ScalarObjective, SequenceSearchPlanner, State

        class FlatWorld:
            history_dim = 0
            def predict(self, st, action, history):
                dx = 1.0 if int(action) == 0 else 0.0
                return State(st.as_array() + np.asarray([dx]))

        class FlatValue:
            action_space = (0, 1)
            def intensities(self, st):
                return 0.0, float(st.as_array()[0])
            def predict_risk_actions(self, states):
                return np.asarray([[1.0, 0.0]])

        planner = SequenceSearchPlanner(
            horizon=1, max_horizon=4, step_stride=1, chunk_size=1,
            beam_width=8, max_history=0, value_weight=1.0,
            adaptive_margin=0.5, risk_action_weight=10.0,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), FlatWorld(), FlatValue(),
            ScalarObjective(0.98), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)

    def test_reset_run_state_resets_cold_start_episode_count(self):
        sys_obj = build_search_system(
            lambda seed: LineWalk(length=5, seed=seed),
            SystemConfig(rounds=1, steps_per_round=20, max_episode_steps=5, horizon=3, seed=0),
            cold_start_mode="alternate",
        )
        sys_obj.behavior._episode_count = 3
        sys_obj.reset_run_state()
        self.assertEqual(sys_obj.behavior._episode_count, 0)

    def test_td_value_propagates_surviving_continuation_over_stale_crash(self):
        from core.arch import LocalForestValue, Signal, State, StateTransition

        # Episode 0 crashes at x=1.0 after 1 step; Episode 1 passes x=1.0 -> x=2.0 -> x=3.0 safely.
        rows = [
            StateTransition(
                state=State([0.0]), action=0, next_state=State([1.0]),
                signal=Signal(dopamine=1.0, pain=1.0, done=True), episode=0, step=0,
            ),
            StateTransition(
                state=State([0.0]), action=0, next_state=State([1.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=0,
            ),
            StateTransition(
                state=State([1.0]), action=0, next_state=State([2.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=1,
            ),
            StateTransition(
                state=State([2.0]), action=0, next_state=State([3.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=2,
            ),
            StateTransition(
                state=State([3.0]), action=0, next_state=State([3.0]),
                signal=Signal(dopamine=1.0, pain=0.0, done=False), episode=1, step=3,
            ),
        ]
        val_td = LocalForestValue(
            n_trees=8, max_depth=3, min_leaf=1, gamma=0.9,
            value_target="td", value_td_iters=6, value_td_damping=0.5,
            drop_drift=False, seed=0,
        )
        val_td.fit(rows)
        _, v_preds = val_td.predict_batch(np.asarray([[1.0], [3.0]]))
        self.assertGreater(float(v_preds[0]), 2.0)
        self.assertGreater(float(v_preds[1]), 2.0)

    def test_boundary_rule_set_retains_unfalsified_rule_when_policy_avoids_boundary(self):
        from core.arch import BoundaryRuleSet

        rng = np.random.RandomState(3)
        safe = rng.uniform(-0.8, 0.8, size=(120, 2))
        unsafe = np.asarray([[0.95, 0.0], [0.96, 0.1], [0.98, -0.1], [1.0, 0.2]])
        rs = BoundaryRuleSet(margin_fraction=0.05)
        rs.fit(np.vstack([safe, unsafe]), np.concatenate([np.zeros(len(safe)), np.ones(len(unsafe))]))
        self.assertGreaterEqual(len(rs.rules_), 1)

        # Next round: policy avoids unsafe region completely (0 positives in replay).
        # Unfalsified rule must still be retained.
        rs.fit(safe, np.zeros(len(safe)))
        self.assertGreaterEqual(len(rs.rules_), 1)
        self.assertTrue(np.all(rs.predict(unsafe) >= 0.99))

    def test_boundary_rule_set_decays_credit_and_derives_refined_rule(self):
        from core.arch import BoundaryRuleSet

        rng = np.random.RandomState(19)
        safe = rng.uniform(-0.15, 0.15, size=(100, 2))
        unsafe = np.asarray([[-0.22, 0.0], [-0.25, 0.1], [0.22, 0.0], [0.25, -0.1]])
        rs = BoundaryRuleSet(margin_fraction=0.0, min_credit=0.2, min_uses_to_keep=2)
        rs.fit(np.vstack([safe, unsafe]), np.concatenate([np.zeros(len(safe)), np.ones(len(unsafe))]))
        self.assertEqual(len(rs.rules_), 1)
        self.assertAlmostEqual(rs.rules_[0].credit, 1.0)

        # Near-miss safe sample at x0=0.19 falsifies |f0| > ~0.184, while replay now only has x0=-0.22 positive.
        # Derived rule should tighten |f0| > 0.19+eps (inheriting credit=1.0) and still protect +0.22!
        safe2 = np.vstack([safe, np.asarray([[0.19, 0.0]])])
        unsafe2 = np.asarray([[-0.22, 0.0], [-0.25, 0.1]])
        rs.fit(np.vstack([safe2, unsafe2]), np.concatenate([np.zeros(len(safe2)), np.ones(len(unsafe2))]))
        self.assertGreaterEqual(len(rs.rules_), 1)
        self.assertAlmostEqual(rs.rules_[0].credit, 1.0)
        self.assertEqual(len(rs._decayed_rules), 1)
        self.assertAlmostEqual(rs._decayed_rules[0].credit, 0.5)
        self.assertGreaterEqual(float(rs.predict(np.asarray([[0.22, 0.0]]))[0]), 0.99)
        self.assertLess(float(rs.predict(np.asarray([[0.19, 0.0]]))[0]), 0.6)

        # Repeated falsifications without usage eventually forget the decayed rule
        safe3 = np.vstack([safe2, np.asarray([[0.185, 0.0], [0.186, 0.0], [0.187, 0.0]])])
        rs.fit(np.vstack([safe3, unsafe2]), np.concatenate([np.zeros(len(safe3)), np.ones(len(unsafe2))]))
        self.assertEqual(len(rs._decayed_rules), 0)

    def test_residual_value_model_preserves_smooth_quadratic_gradient(self):
        from core.arch import LocalForestValue, Signal, State, StateTransition

        rng = np.random.RandomState(5)
        rows = []
        for ep in range(30):
            x0 = float(rng.uniform(-1.0, 1.0))
            for step in range(4):
                x1 = x0 * 0.9
                dop = max(0.0, 1.0 - x1 * x1)
                rows.append(StateTransition(
                    state=State([x0]), action=0, next_state=State([x1]),
                    signal=Signal(dopamine=dop, pain=0.0, done=False),
                    episode=ep, step=step,
                ))
                x0 = x1
        val = LocalForestValue(
            n_trees=8, max_depth=3, min_leaf=2, gamma=0.9,
            value_target="td", value_td_iters=4, value_td_damping=0.5,
            value_model="residual", value_ridge=0.5, drop_drift=False, seed=0,
        )
        val.fit(rows)
        _, preds = val.predict_batch(np.asarray([[0.0], [0.5], [1.0]]))
        self.assertGreater(float(preds[0]), float(preds[1]))
        self.assertGreater(float(preds[1]), float(preds[2]))


if __name__ == "__main__":
    unittest.main()
