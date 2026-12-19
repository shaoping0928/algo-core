"""Contract and convergence tests for the architecture layer."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    AlwaysCondition,
    BeliefFilter,
    ContextCondition,
    CueWalk,
    EdgeBank,
    EligibilityTrace,
    FeatureGate,
    FittedQ,
    FixedGoal,
    LineWalk,
    LocalTransitionLearner,
    Node,
    NodeBank,
    NodeFeatureMap,
    NullMemory,
    PointMass,
    PointMassGoal,
    RBFFeatureMap,
    RidgeWorldModel,
    RiskAwareQPlanner,
    RolloutPlanner,
    Rule,
    RuleBank,
    RuleEffect,
    RuleExecutor,
    RuleLearner,
    RuleOutcome,
    RulePlanner,
    RuleSelector,
    ScalarObjective,
    SlotNodeBank,
    SlotUtilityGate,
    State,
    SystemConfig,
    TerminationModel,
    TransitionRequest,
    VectorCondition,
    WindowMemory,
    build_reference_q_system,
    build_reference_system,
    build_slot_growth_system,
)
from core.arch.types import Plan, Signal, StateTransition  # noqa: E402


def _system(rounds: int = 4, steps: int = 400) -> object:
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=20,
        horizon=3,
        epsilon=0.5,
        epsilon_decay=0.4,
        seed=0,
    )
    return build_reference_system(
        lambda seed: LineWalk(length=5, seed=seed), config,
    )


class ArchitectureContractTests(unittest.TestCase):
    def test_state_and_plan_contracts(self):
        system = _system(rounds=1, steps=100)
        state = system.state(np.eye(5)[2], np.zeros(0))
        self.assertEqual(state.dim, 5)
        plan = system.planner.plan(
            state, system.world, system.value, system.objective,
            system.action_space, np.zeros(0),
        )
        self.assertEqual(len(plan.actions), 3)
        self.assertEqual(len(plan.states), 3)
        predicted = system.world.predict(state, 1, np.zeros(0))
        self.assertEqual(predicted.dim, 5)

    def test_value_field_is_defined_off_data(self):
        system = _system(rounds=1, steps=100)
        imagined = State(np.asarray([0.0, 0.0, 0.5, 0.5, 0.0]))
        pain, value = system.value.intensities(imagined)
        self.assertTrue(np.isfinite(pain))
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(pain, 0.0)
        self.assertLessEqual(pain, 1.0)

    def test_world_model_learns_the_toy_transition(self):
        system = _system(rounds=2, steps=300)
        transitions = system.collect_round()
        system.fit(transitions)
        state = system.state(np.eye(5)[2], np.zeros(0))
        right = system.world.predict(state, 1, np.zeros(0)).as_array()
        left = system.world.predict(state, 0, np.zeros(0)).as_array()
        self.assertEqual(int(np.argmax(right)), 3)
        self.assertEqual(int(np.argmax(left)), 1)


class ArchitectureLoopTests(unittest.TestCase):
    def test_real_action_history_reaches_planner_and_resets(self):
        class FourSteps:
            action_space = (0, 1)
            obs_dim = 1

            def __init__(self, _seed):
                pass

            def reset(self):
                self.step_index = 0
                return np.zeros(1)

            def step(self, _action):
                self.step_index += 1
                done = self.step_index == 4
                return np.asarray([self.step_index]), Signal(done=done), done

        class RecordingPlanner:
            def __init__(self):
                self.histories = []

            def plan(self, state, world, value, objective, action_space, history):
                self.histories.append(tuple(history))
                return Plan([int(state.as_array()[0]) % 2], [state], 0.0)

        system = build_reference_q_system(FourSteps, SystemConfig(
            epsilon=0.0, steps_per_round=8, max_history=2,
        ))
        recorder = RecordingPlanner()
        system.policy.planner = recorder
        rows = system.collect_round()
        expected = [(), (0.0,), (1.0, 0.0), (0.0, 1.0)] * 2
        self.assertEqual(recorder.histories, expected)
        self.assertEqual([tuple(row.history) for row in rows], expected)
        recorder.histories.clear()
        system.evaluate(worlds=2)
        self.assertEqual(recorder.histories, expected)

    def test_loop_converges_on_the_analytic_walk(self):
        system = _system(rounds=4, steps=400)
        history = system.run()
        self.assertEqual(len(history), 4)
        final = history[-1]
        self.assertGreaterEqual(final["success_rate"], 0.8)
        self.assertLessEqual(final["pain_rate"], 0.1)

        analytic = LineWalk(length=5, seed=0).analytic_values()
        learned = []
        for pos in range(5):
            state = system.state(np.eye(5)[pos], np.zeros(0))
            _pain, value = system.value.intensities(state)
            learned.append(value)
        learned = np.asarray(learned)
        # The value field is a function over the shared state, not a table:
        # it ranks the middle positions toward the goal.
        self.assertGreater(learned[3], learned[2])
        self.assertGreater(learned[2], 0.8)
        self.assertGreater(learned[1], 0.8)
        self.assertTrue(np.allclose(learned[1:4], analytic[1:4], atol=0.1))

    def test_collection_normalizes_environment_done_into_training_signal(self):
        class MismatchedTerminal:
            action_space = (0, 1)
            obs_dim = 1

            def __init__(self, _seed):
                self.t = 0

            def reset(self):
                self.t = 0
                return np.asarray([0.0])

            def step(self, _action):
                self.t += 1
                return np.asarray([1.0]), Signal(), True

        config = SystemConfig(
            rounds=1, steps_per_round=1, max_episode_steps=2,
        )
        system = build_reference_system(
            MismatchedTerminal, config,
        )
        transition = system.collect_round(steps=1)[0]
        self.assertTrue(transition.signal.done)

    def test_world_pain_details_are_scoped_to_each_world(self):
        class FirstWorldPain:
            action_space = (0, 1)
            obs_dim = 1

            def __init__(self, seed):
                self.pain = int(seed) == 10

            def reset(self):
                return np.asarray([0.0])

            def step(self, _action):
                signal = Signal(pain=1.0) if self.pain else Signal()
                return np.asarray([1.0]), signal, True

        config = SystemConfig(rounds=1, steps_per_round=1, max_episode_steps=1)
        system = build_reference_system(FirstWorldPain, config)
        result = system.evaluate(worlds=2, seed_base=10, details=True)
        self.assertEqual(result["world_pains"], [1.0, 0.0])
        self.assertEqual(result["pain_rate"], 0.5)

    def test_point_mass_goal_terminal_bonus_and_timeout_feedback(self):
        env = PointMassGoal(seed=7, cap=1)
        obs = env.reset()
        self.assertGreaterEqual(float(obs[0]), 0.8)
        self.assertLessEqual(float(obs[0]), 1.2)
        _next, timeout, done = env.step(1)
        self.assertTrue(done)
        self.assertTrue(timeout.done)
        self.assertEqual(timeout.dopamine, 0.0)
        self.assertEqual(timeout.pain, 0.0)

        env.p = 0.0
        env.v = 0.0
        env.t = 0
        _next, success, done = env.step(1)
        self.assertTrue(done)
        self.assertTrue(success.done)
        self.assertEqual(success.dopamine, 10.0)
        self.assertEqual(success.pain, 0.0)


class ArchitectureMemoryTests(unittest.TestCase):
    def _system(self, memory, rounds: int = 2, steps: int = 300):
        config = SystemConfig(
            rounds=rounds,
            steps_per_round=steps,
            max_episode_steps=3,
            horizon=2,
            epsilon=0.3,
            epsilon_decay=0.5,
            seed=0,
        )
        return build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=memory, quadratic=True,
        )

    def test_window_memory_recovers_the_hidden_cue(self):
        null_history = self._system(NullMemory()).run()
        window_history = self._system(WindowMemory(4, 3)).run()
        self.assertLessEqual(null_history[-1]["success_rate"], 0.7)
        self.assertGreaterEqual(window_history[-1]["success_rate"], 0.9)


class ArchitectureConvergenceTests(unittest.TestCase):
    def test_fitted_q_converges_with_a_target_network(self):
        config = SystemConfig(
            rounds=8,
            steps_per_round=100,
            max_episode_steps=20,
            horizon=3,
            epsilon=0.5,
            epsilon_decay=0.6,
            seed=0,
        )
        system = build_reference_q_system(
            lambda seed: LineWalk(7, seed, scalar=True), config,
            quadratic=True, ridge=1e-2, inner_iters=8, tau=0.3,
        )
        reference = LineWalk(7, 0, scalar=True)
        _q_star, value_star = reference.analytic_q(config.gamma)
        errors = []
        metrics = {}
        for round_index in range(8):
            if round_index > 0:
                system.behavior.epsilon = max(
                    0.05, 0.5 * (0.6 ** round_index),
                )
            system.fit(system.collect_round())
            metrics = system.evaluate()
            values = []
            for pos in range(1, reference.goal):
                state = system.state(
                    np.asarray([pos / 6.0]), np.zeros(0),
                )
                values.append(
                    float(np.max(system.value.q_values(state)))
                )
            errors.append(float(np.sqrt(np.mean(
                (np.asarray(values) - value_star[1:reference.goal]) ** 2
            ))))
        self.assertLess(errors[-1], 0.05)
        self.assertLess(errors[-1], errors[0])
        for previous, current in zip(errors, errors[1:]):
            self.assertLessEqual(current, previous + 0.05)
        self.assertGreaterEqual(metrics["success_rate"], 0.9)


class ArchitectureBeliefTests(unittest.TestCase):
    def test_belief_filter_tracks_the_hidden_velocity(self):
        config = SystemConfig(
            rounds=2,
            steps_per_round=300,
            max_episode_steps=30,
            horizon=3,
            epsilon=0.5,
            epsilon_decay=0.5,
            seed=0,
        )
        memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config,
            memory=memory, quadratic=True,
            ridge=1e-2, inner_iters=4, tau=0.3,
        )
        system.fit(system.collect_round())
        metrics = system.evaluate(worlds=4)
        self.assertLess(metrics["mean_prediction_error"], 0.02)

        env = PointMass(seed=0)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        memory.reset()
        memory.update(obs)
        history = np.zeros(0, dtype=float)
        errors = []
        for _ in range(10):
            state = system.state(obs, history)
            action = int(system.policy.act(state))
            predicted = system.world.predict(state, action, history)
            next_obs, signal, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float)
            next_history = np.concatenate([[float(action)], history])[:4]
            observed = system._observed(next_obs, next_history)
            memory.correct(predicted, observed)
            errors.append(abs(float(memory.vector()[0]) - float(env.v)))
            history = next_history
            obs = next_obs
            if done:
                break
        self.assertLess(float(np.mean(errors)), 0.25)


class ArchitectureFeatureTests(unittest.TestCase):
    def test_rbf_features_are_local(self):
        features = RBFFeatureMap(n_centers=2, seed=0)
        features.fit(np.asarray([[0.0], [0.0], [1.0], [1.0]]))
        near = features.transform(np.asarray([[0.0]]))[0]
        far = features.transform(np.asarray([[100.0]]))[0]
        self.assertGreater(float(np.max(near[:-1])), 0.9)
        self.assertLess(float(np.max(far[:-1])), 1e-6)
        self.assertEqual(float(far[-1]), 1.0)

    def test_fitted_q_downweights_prediction_errors(self):
        clean = StateTransition(
            state=State(np.asarray([1.0])),
            action=0,
            next_state=State(np.asarray([1.0])),
            signal=Signal(dopamine=1.0, done=True),
            prediction_error=0.0,
        )
        noisy = StateTransition(
            state=State(np.asarray([1.0])),
            action=0,
            next_state=State(np.asarray([1.0])),
            signal=Signal(dopamine=-1.0, done=True),
            prediction_error=100.0,
        )
        plain = FittedQ(
            1, (0,), gamma=0.9, ridge=1e-6,
            inner_iters=1, tau=0.5,
        )
        plain.fit([clean, noisy])
        weighted = FittedQ(
            1, (0,), gamma=0.9, ridge=1e-6,
            inner_iters=1, tau=0.5, error_weighting=True,
        )
        weighted.fit([clean, noisy])
        plain_q = float(plain.q_values(State(np.asarray([1.0])))[0])
        weighted_q = float(weighted.q_values(State(np.asarray([1.0])))[0])
        self.assertGreater(weighted_q, plain_q + 0.2)

    def test_risk_aware_planner_vetoes_predicted_pain(self):
        class _World:
            def predict(self, state, action, history):
                return State(np.asarray([1.0 if action == 0 else 2.0]))

        class _Value:
            def q_values(self, state):
                if float(state.as_array()[0]) == 0.0:
                    return np.asarray([1.0, 2.0])
                return np.zeros(2)

            def intensities(self, state):
                pain = 1.0 if float(state.as_array()[0]) == 2.0 else 0.0
                return pain, 0.0

        planner = RiskAwareQPlanner(
            blend=0.5, risk_weight=0.0, veto_threshold=0.5,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), _World(), _Value(),
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 0)

    def test_multi_step_q_planner_uses_the_configured_horizon(self):
        class _World:
            def predict(self, state, action, history):
                return State(np.asarray([
                    float(state.as_array()[0]) + 1.0,
                ]))

        class _Value:
            def q_values(self, state):
                return np.asarray([1.0, 0.0])

            def intensities(self, state):
                return 0.0, 1.0

        state = State(np.asarray([0.0]))
        one_step = RiskAwareQPlanner(horizon=1, blend=1.0).plan(
            state, _World(), _Value(), ScalarObjective(0.9),
            (0, 1), np.zeros(0),
        )
        three_step = RiskAwareQPlanner(horizon=3, blend=1.0).plan(
            state, _World(), _Value(), ScalarObjective(0.9),
            (0, 1), np.zeros(0),
        )
        self.assertEqual(len(one_step.actions), 1)
        self.assertEqual(len(three_step.actions), 3)
        self.assertEqual(three_step.actions, [0, 0, 0])

    def test_rollout_histories_keep_branch_actions_separate(self):
        class World:
            outcomes = True
            signal_weights = True

            def __init__(self):
                self.states = []
                self.signals = []

            def predict(self, state, action, history):
                self.states.append((action, tuple(history)))
                return state

            def predict_signal(self, state, action, history):
                self.signals.append((action, tuple(history)))
                reward = float(history[0] == 1.0)
                return Signal(dopamine=reward)

        class Value:
            def q_values(self, state):
                return np.zeros(2)

            def intensities(self, state):
                return 0.0, 0.0

        root = np.asarray([8.0, 9.0])
        state, objective, actions = State(np.zeros(1)), ScalarObjective(), (0, 1)
        world = World()
        plan = RiskAwareQPlanner(blend=1.0, horizon=2, max_history=2).plan(
            state, world, Value(), objective, actions, root,
        )
        expected = [
            (0, (8.0, 9.0)), (0, (0.0, 8.0)),
            (1, (8.0, 9.0)), (0, (1.0, 8.0)),
        ]
        self.assertEqual(world.states, expected)
        self.assertEqual(world.signals, expected)
        self.assertEqual(plan.first_action, 1)
        world.states.clear()
        RolloutPlanner(horizon=2, max_history=2).plan(
            state, world, Value(), objective, actions, root,
        )
        self.assertEqual(world.states, [
            (first, (8.0, 9.0)) if step == 0 else (second, (float(first), 8.0))
            for first in actions for second in actions for step in (0, 1)
        ])
        np.testing.assert_array_equal(root, [8.0, 9.0])

    def test_risk_planner_consumes_termination_probabilities(self):
        class _Termination:
            def predict(self, state, action):
                return {
                    1: {
                        "done": 0.0,
                        "pain": 1.0 if int(action) == 0 else 0.0,
                        "goal": 0.0,
                    },
                }

        class _World:
            def predict(self, state, action, history):
                return State(np.asarray([1.0 if action == 0 else 2.0]))

        class _Value:
            def q_values(self, state):
                return np.asarray([1.0, 1.0])

            def intensities(self, state):
                return 0.0, 0.0

        planner = RiskAwareQPlanner(
            horizon=1, blend=1.0, risk_weight=1.0,
            veto_threshold=0.5, termination=_Termination(),
        )
        plan = planner.plan(
            State(np.asarray([0.0])), _World(), _Value(),
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)

    def test_rollout_accumulates_dopamine_and_one_step_survival(self):
        class World:
            outcomes = True
            signal_weights = True

            def predict(self, state, action, history):
                return State(state.as_array() + 1.0)

            def predict_signal(self, state, action, history):
                return Signal(dopamine=2.0)

        class Termination:
            def predict(self, state, action):
                return {1: {"done": 0.25}, 3: {"done": 1.0}}

        class Value:
            def q_values(self, state):
                return np.asarray([4.0])

        planner = RiskAwareQPlanner(
            horizon=3, blend=1.0, termination=Termination(),
        )
        plan = planner.plan(
            State(np.zeros(1)), World(), Value(), ScalarObjective(0.9),
            (0,), np.zeros(0),
        )
        discount = 0.9 * 0.75
        self.assertEqual(len(plan.actions), 3)
        self.assertAlmostEqual(
            -plan.cost, 2.0 * (1.0 + discount + discount ** 2) + 4.0 * discount ** 3,
        )

    def test_system_fits_and_passes_a_termination_model(self):
        config = SystemConfig(
            rounds=1, steps_per_round=16, max_episode_steps=3,
            horizon=2, epsilon=0.3, seed=0,
            multi_step_planner=True,
        )
        system = build_reference_q_system(
            lambda seed: LineWalk(length=5, seed=seed), config,
            quadratic=True, ridge=1e-2, inner_iters=2, tau=0.3,
            lookahead=True, termination=True,
        )
        transitions = system.collect_round()
        system.fit(transitions)
        self.assertIsNotNone(system.termination)
        self.assertIs(system.planner.termination, system.termination)
        self.assertTrue(system.termination.weights)
        self.assertIn(1, system.termination.weights)
        self.assertIn(2, system.termination.weights)

    def test_q_stack_planner_horizon_is_opt_in(self):
        factory = lambda seed: LineWalk(length=5, seed=seed)
        base = build_reference_q_system(
            factory, SystemConfig(horizon=4, seed=0), lookahead=True,
        )
        self.assertEqual(base.planner.horizon, 1)

        multi = build_reference_q_system(
            factory,
            SystemConfig(horizon=4, seed=0, multi_step_planner=True),
            lookahead=True,
        )
        self.assertEqual(multi.planner.horizon, 4)

    def test_termination_requires_lookahead(self):
        with self.assertRaises(ValueError):
            build_reference_q_system(
                lambda seed: LineWalk(length=5, seed=seed),
                SystemConfig(seed=0), lookahead=False, termination=True,
            )
        bank = SlotNodeBank(
            max_nodes=5, slot_dim=1, active=5,
            kinds=["observed"] * 5,
        )
        with self.assertRaises(ValueError):
            build_reference_q_system(
                lambda seed: LineWalk(length=5, seed=seed),
                SystemConfig(seed=0), lookahead=True,
                edge_lookahead=True, termination=True,
                node_bank=bank, edge_bank=EdgeBank(),
            )

    def test_rbf_q_ranks_braking_above_continuation(self):
        config = SystemConfig(
            rounds=4, steps_per_round=300, max_episode_steps=30,
            horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=0,
        )
        memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config, memory=memory,
            quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
            feature_map="rbf", normalize=True, risk_weight=1.0,
            replay_size=1500,
        )
        system.run()
        state = State(np.asarray([0.09, -1.3]))
        q_values = system.value.q_values(state)
        self.assertEqual(int(np.argmax(q_values)), 2)

    def test_replay_grows_the_training_set(self):
        config = SystemConfig(
            rounds=2, steps_per_round=50, max_episode_steps=10,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
            replay_size=80,
        )
        system = build_reference_system(
            lambda seed: LineWalk(length=5, seed=seed), config,
        )
        history = system.run()
        self.assertGreater(history[-1]["training_rows"], 50)


class ArchitectureOutcomeTests(unittest.TestCase):
    def _transition(self, state, action, signal, next_state=None):
        state = np.asarray(state, dtype=float)
        return StateTransition(
            state=State(state),
            action=int(action),
            next_state=State(
                state if next_state is None else np.asarray(next_state, dtype=float)
            ),
            signal=signal,
        )

    def test_world_model_predicts_terminal_outcomes(self):
        rows = []
        cliff = [1.0, 0.0]
        goal = [0.0, 1.0]
        for _ in range(8):
            rows.append(self._transition(
                cliff, 0, Signal(pain=1.0, done=True),
            ))
            rows.append(self._transition(
                cliff, 1, Signal(),
            ))
            rows.append(self._transition(
                goal, 0, Signal(),
            ))
            rows.append(self._transition(
                goal, 1, Signal(dopamine=1.0, done=True),
            ))
        world = RidgeWorldModel(
            2, (0, 1), outcomes=True,
            outcome_ridge=1e-6, positive_weight=1.0,
        )
        world.fit(rows)
        cliff_pain = world.predict_signal(State(np.asarray(cliff)), 0, np.zeros(0))
        cliff_safe = world.predict_signal(State(np.asarray(cliff)), 1, np.zeros(0))
        goal_safe = world.predict_signal(State(np.asarray(goal)), 0, np.zeros(0))
        goal_hit = world.predict_signal(State(np.asarray(goal)), 1, np.zeros(0))
        self.assertGreater(cliff_pain.pain, 0.9)
        self.assertTrue(cliff_pain.done)
        self.assertLess(cliff_safe.pain, 0.1)
        self.assertFalse(cliff_safe.done)
        self.assertLess(goal_safe.dopamine, 0.1)
        self.assertFalse(goal_safe.done)
        self.assertGreater(goal_hit.dopamine, 0.9)
        self.assertTrue(goal_hit.done)

    def test_termination_model_predicts_horizon_risk(self):
        signals = [Signal(), Signal(), Signal(), Signal(pain=1.0, done=True)]
        rows = []
        for step in range(4):
            state = np.zeros(4, dtype=float)
            state[step] = 1.0
            rows.append(StateTransition(
                state=State(state),
                action=0,
                next_state=State(state.copy()),
                signal=signals[step],
                episode=0,
                step=step,
            ))
        model = TerminationModel(
            4, (0,), horizons=(1, 2, 4),
            ridge=1e-6, positive_weight=1.0,
        )
        model.fit(rows)
        first = model.predict(State(np.asarray([1.0, 0.0, 0.0, 0.0])), 0)
        before_end = model.predict(State(np.asarray([0.0, 0.0, 1.0, 0.0])), 0)
        at_end = model.predict(State(np.asarray([0.0, 0.0, 0.0, 1.0])), 0)
        self.assertLess(first[1]["done"], 0.1)
        self.assertGreater(first[4]["done"], 0.9)
        self.assertLess(before_end[1]["done"], 0.1)
        self.assertGreater(before_end[2]["done"], 0.9)
        self.assertGreater(at_end[1]["pain"], 0.9)

    def test_termination_refit_discards_censored_long_windows(self):
        state = State(np.zeros(1))
        model = TerminationModel(1, (0,), horizons=(1, 3))
        terminal = StateTransition(state, 0, state, Signal(done=True))
        model.fit([terminal])
        self.assertGreater(model.predict(state, 0)[3]["done"], 0.9)
        model.fit([StateTransition(state, 0, state, Signal())])
        self.assertEqual(set(model.predict(state, 0)), {1})

    def test_outcome_planner_prefers_a_predicted_goal(self):
        class _World:
            outcomes = True
            signal_weights = np.ones((1, 3))

            def predict(self, state, action, history):
                return State(np.asarray([1.0 if action == 0 else 2.0]))

            def predict_signal(self, state, action, history):
                if action == 0:
                    return Signal(pain=1.0, done=True)
                return Signal(dopamine=1.0, done=True)

        class _Value:
            def q_values(self, state):
                if float(state.as_array()[0]) == 0.0:
                    return np.asarray([1.0, 0.0])
                return np.zeros(2)

            def intensities(self, state):
                return 0.0, 0.0

        planner = RiskAwareQPlanner(
            blend=0.5, risk_weight=0.0, veto_threshold=0.5,
            goal_bonus=10.0,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), _World(), _Value(),
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)


class ArchitectureRuleTests(unittest.TestCase):
    def test_conditions_and_effects_are_discrete(self):
        state = State(np.asarray([0.2, 0.1]))
        condition = VectorCondition(
            np.asarray([0.0, 0.0]), radius=0.5,
        )
        self.assertTrue(condition.matches(state, {}))
        self.assertFalse(condition.matches(State(np.asarray([1.0, 0.0])), {}))

        stage = ContextCondition("stage", 1)
        self.assertTrue(stage.matches(state, {"stage": 1}))
        self.assertFalse(stage.matches(state, {"stage": 0}))

        delta = RuleEffect(delta=np.asarray([1.0, 0.0]))
        np.testing.assert_allclose(
            delta.outcome(State(np.asarray([0.0, 0.0]))),
            np.asarray([1.0, 0.0]),
        )
        target = RuleEffect(target=np.asarray([2.0, 3.0]))
        np.testing.assert_allclose(
            target.outcome(State(np.asarray([0.0, 0.0]))),
            np.asarray([2.0, 3.0]),
        )
        self.assertAlmostEqual(
            delta.match(np.asarray([1.0, 0.0]), State(np.zeros(2))),
            1.0,
        )
        self.assertLess(
            delta.match(np.asarray([2.0, 0.0]), State(np.zeros(2))),
            1.0,
        )

    def test_rule_effect_indices_update_selected_coordinates(self):
        state = State(np.asarray([0.0, 0.0, 0.0]))
        target = RuleEffect(
            target=np.asarray([1.0]), indices=np.asarray([0]),
        )
        np.testing.assert_allclose(
            target.outcome(state), [1.0, 0.0, 0.0],
        )
        delta = RuleEffect(
            delta=np.asarray([2.0]), indices=np.asarray([2]),
        )
        np.testing.assert_allclose(
            delta.outcome(state), [0.0, 0.0, 2.0],
        )

    def test_selector_uses_the_desired_outcome(self):
        bank = RuleBank()
        right = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0, 0.0])),
            action=0,
        ))
        up = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([0.0, 1.0])),
            action=1,
        ))
        selector = RuleSelector()
        state = State(np.asarray([0.0, 0.0]))
        right_request = TransitionRequest(
            level=0, desired=np.asarray([1.0, 0.0]),
        )
        up_request = TransitionRequest(
            level=0, desired=np.asarray([0.0, 1.0]),
        )
        self.assertEqual(
            selector.select(bank, 0, state, right_request).rule.id,
            right.id,
        )
        self.assertEqual(
            selector.select(bank, 0, state, up_request).rule.id,
            up.id,
        )

    def test_selector_respects_the_desired_mask(self):
        bank = RuleBank()
        up = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([0.0, 1.0])),
            support=5, successes=5.0,
        ))
        right = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0, 0.0])),
            support=5, successes=5.0,
        ))
        selector = RuleSelector()
        state = State(np.asarray([0.0, 0.0]))
        full = selector.select(
            bank, 0, state,
            TransitionRequest(level=0, desired=np.asarray([1.0, 1.5])),
        )
        self.assertEqual(full.rule.id, up.id)
        masked = selector.select(
            bank, 0, state,
            TransitionRequest(
                level=0, desired=np.asarray([1.0, 1.5]),
                desired_mask=np.asarray([True, False]),
            ),
        )
        self.assertEqual(masked.rule.id, right.id)

    def test_selector_uses_reliability_and_cost(self):
        bank = RuleBank()
        reliable = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=10, successes=10.0, cost=1.0,
        ))
        unreliable = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=10, successes=0.0, cost=1.0,
        ))
        expensive = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=10, successes=10.0, cost=100.0,
        ))
        selector = RuleSelector(cost_weight=0.1)
        selection = selector.select(
            bank, 0, State(np.asarray([0.0])),
            TransitionRequest(level=0, desired=np.asarray([1.0])),
            top_k=3,
        )
        self.assertEqual(selection.rule.id, reliable.id)
        self.assertGreater(
            selection.candidates[0][0],
            dict(
                (rule.id, score) for score, rule in selection.candidates
            )[expensive.id],
        )
        scores = {
            rule.id: score for score, rule in selection.candidates
        }
        self.assertGreater(scores[reliable.id], scores[unreliable.id])

    def test_rule_bank_capacity_and_prune(self):
        bank = RuleBank(max_rules=2)
        first = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
        ))
        second = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=5, successes=5.0,
        ))
        third = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=10, successes=10.0,
        ))
        self.assertEqual(len(bank), 2)
        self.assertNotIn(first.id, bank)
        self.assertIn(second.id, bank)
        self.assertIn(third.id, bank)

        prune_bank = RuleBank()
        low = prune_bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
        ))
        kept = prune_bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            support=5, successes=5.0,
        ))
        self.assertGreaterEqual(prune_bank.prune(min_support=2), 1)
        self.assertNotIn(low.id, prune_bank)
        self.assertIn(kept.id, prune_bank)

    def test_rule_executor_primitive_and_imagined_safety(self):
        bank = RuleBank()
        rule = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=0,
        ))
        executor = RuleExecutor(bank, RuleSelector())
        state = State(np.asarray([0.0]))
        request = TransitionRequest(level=0, desired=np.asarray([1.0]))
        outcome = executor.execute(state, request)
        self.assertTrue(outcome.success)
        np.testing.assert_allclose(outcome.state.as_array(), [1.0])
        self.assertEqual(int(rule.support), 1)
        self.assertEqual(float(rule.successes), 1.0)

        imagined = executor.execute(state, request, learn=False)
        np.testing.assert_allclose(imagined.state.as_array(), [1.0])
        self.assertEqual(int(rule.support), 1)
        self.assertEqual(float(rule.successes), 1.0)

    def test_rule_executor_expands_a_composite_request(self):
        bank = RuleBank()
        first = bank.add(Rule(
            level=0,
            condition=VectorCondition(np.asarray([0.0]), radius=0.5),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        second = bank.add(Rule(
            level=0,
            condition=VectorCondition(np.asarray([1.0]), radius=0.5),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        stage = bank.compose(
            (first.id, second.id),
            level=1,
            condition=ContextCondition("stage", 0),
            effect=RuleEffect(target=np.asarray([2.0]), duration=2),
        )
        executor = RuleExecutor(bank, RuleSelector())
        outcome = executor.execute(
            State(np.asarray([0.0])),
            TransitionRequest(
                level=1, desired=np.asarray([2.0]),
                context={"stage": 0},
            ),
        )
        self.assertTrue(outcome.success)
        np.testing.assert_allclose(outcome.state.as_array(), [2.0])
        self.assertEqual(
            set(outcome.rule_ids),
            {stage.id, first.id, second.id},
        )
        self.assertEqual(outcome.actions, (1, 1))
        self.assertEqual(len(outcome.states), 2)
        np.testing.assert_allclose(outcome.states[-1].as_array(), [2.0])
        self.assertEqual(int(stage.support), 1)
        self.assertEqual(float(stage.successes), 1.0)

    def test_macro_rule_requirement_projects_to_frame_level(self):
        bank = RuleBank()
        frame = bank.add(Rule(
            level=0,
            condition=AlwaysCondition(),
            effect=RuleEffect(
                delta=np.asarray([1.0]), indices=np.asarray([0]),
            ),
            action=1, support=5, successes=5.0,
        ))
        macro = bank.compose(
            (frame.id,),
            level=1,
            condition=AlwaysCondition(),
            effect=RuleEffect(
                target=np.asarray([1.0, 1.0]),
                indices=np.asarray([1, 2]),
            ),
            requirement=RuleEffect(
                target=np.asarray([1.0]), indices=np.asarray([0]),
            ),
        )
        executor = RuleExecutor(
            bank, RuleSelector(), learn=False, tolerance=0.02,
        )
        outcome = executor.execute(
            State(np.asarray([0.0, 0.0, 0.0])),
            TransitionRequest(
                level=1,
                desired=np.asarray([0.0, 1.0, 1.0]),
                desired_mask=np.asarray([False, True, True]),
            ),
        )
        self.assertTrue(outcome.success)
        np.testing.assert_allclose(
            outcome.state.as_array(), [1.0, 1.0, 1.0],
        )
        self.assertEqual(outcome.actions, (1,))
        np.testing.assert_allclose(macro.requirement.target, [1.0])

    def test_nested_rule_shares_deadline_and_propagates_failure(self):
        bank = RuleBank()
        frame = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])), action=1,
        ))
        middle = bank.compose(
            (frame.id,), 1, AlwaysCondition(),
            RuleEffect(delta=np.asarray([2.0]), duration=2),
        )
        macro = bank.compose(
            (middle.id,), 2, AlwaysCondition(),
            RuleEffect(target=np.asarray([4.0]), duration=3),
        )
        start = State(np.zeros(1))
        request = TransitionRequest(level=2, deadline=3)
        outcome = RuleExecutor(bank, RuleSelector(), learn=False).execute(start, request)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.steps, 3)
        self.assertEqual(outcome.actions, (1, 1, 1))

        def fail_at_target(state, rule, request):
            return RuleOutcome(state=State(np.asarray([2.0])), success=False)

        failed = RuleExecutor(
            bank, RuleSelector(), primitive=fail_at_target, learn=False,
        ).execute(start, TransitionRequest(level=1))
        self.assertFalse(failed.success)
        self.assertEqual(failed.steps, 1)

        macro.requirement = RuleEffect(target=np.asarray([3.0]))
        (split,) = bank.split(macro.id, [AlwaysCondition()])
        self.assertIs(split.requirement, macro.requirement)

    def test_rule_learner_creates_and_reinforces(self):
        bank = RuleBank()
        learner = RuleLearner(
            bank,
            error_threshold=0.05,
            effect_rate=0.5,
            condition_factory=lambda state, context: VectorCondition(
                state.as_array(), radius=0.1,
            ),
        )
        state = State(np.asarray([0.0]))
        rule = learner.observe(
            0, state, 1, State(np.asarray([1.0])), Signal(),
            prediction_error=1.0,
        )
        self.assertIsNotNone(rule)
        self.assertEqual(len(bank), 1)
        np.testing.assert_allclose(rule.effect.delta, [1.0])
        self.assertEqual(int(rule.support), 0)

        same = learner.observe(
            0, state, 1, State(np.asarray([1.0])), Signal(),
            prediction_error=0.0,
        )
        self.assertEqual(same.id, rule.id)
        self.assertEqual(len(bank), 1)
        self.assertEqual(int(rule.support), 1)
        self.assertEqual(float(rule.successes), 1.0)

        learner.observe(
            0, state, 1, State(np.asarray([2.0])), Signal(),
            prediction_error=1.0,
        )
        self.assertEqual(int(rule.support), 2)
        self.assertEqual(float(rule.failures), 1.0)
        np.testing.assert_allclose(rule.effect.delta, [1.5])

    def test_rule_learner_restricts_effect_to_micro_indices(self):
        bank = RuleBank()
        learner = RuleLearner(
            bank,
            error_threshold=0.05,
            effect_rate=0.5,
            condition_factory=lambda state, context: VectorCondition(
                state.as_array(), radius=0.1,
            ),
        )
        state = State(np.asarray([0.0, 0.0, 0.0]))
        rule = learner.observe(
            0, state, 1, State(np.asarray([1.0, 5.0, 5.0])),
            Signal(), prediction_error=float("inf"),
            effect_indices=np.asarray([0]),
        )
        self.assertIsNotNone(rule)
        np.testing.assert_allclose(rule.effect.delta, [1.0])
        np.testing.assert_array_equal(rule.effect.indices, [0])

        learner.observe(
            0, state, 1, State(np.asarray([3.0, 5.0, 5.0])),
            Signal(), prediction_error=1.0,
            effect_indices=np.asarray([0]),
        )
        np.testing.assert_allclose(rule.effect.delta, [2.0])

    def test_rule_learner_composition_gate(self):
        bank = RuleBank()
        first = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
        ))
        second = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
        ))
        learner = RuleLearner(bank)
        effect = RuleEffect(target=np.asarray([2.0]), duration=2)
        condition = ContextCondition("stage", 0)
        rejected = learner.compose_if_better(
            (first.id, second.id), 1, condition, effect,
            validate=lambda rule: False,
        )
        self.assertIsNone(rejected)
        self.assertEqual(len(bank), 2)

        accepted = learner.compose_if_better(
            (first.id, second.id), 1, condition, effect,
            validate=lambda rule: True,
        )
        self.assertIsNotNone(accepted)
        self.assertEqual(len(bank), 3)
        self.assertFalse(accepted.primitive)
        self.assertEqual(accepted.children, (first.id, second.id))


    def test_fixed_goal_request_and_distance(self):
        goal = FixedGoal(
            np.asarray([2.0]), level=1,
            mask=np.asarray([True]), tolerance=0.1,
        )
        state = State(np.asarray([1.0]))
        self.assertAlmostEqual(goal.distance(state), 1.0)
        self.assertFalse(goal.satisfied(state))
        self.assertTrue(goal.satisfied(State(np.asarray([1.95]))))
        request = goal.request(state)
        self.assertEqual(request.level, 1)
        np.testing.assert_allclose(request.desired, [2.0])
        self.assertTrue(bool(request.desired_mask[0]))

    def test_rule_planner_returns_a_rule_plan(self):
        bank = RuleBank()
        first = bank.add(Rule(
            level=0,
            condition=VectorCondition(np.asarray([0.0]), radius=0.5),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        second = bank.add(Rule(
            level=0,
            condition=VectorCondition(np.asarray([1.0]), radius=0.5),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        stage = bank.compose(
            (first.id, second.id),
            level=1,
            condition=ContextCondition("stage", 0),
            effect=RuleEffect(target=np.asarray([2.0]), duration=2),
        )
        class _Fallback:
            def __init__(self):
                self.called = False

            def plan(self, state, world, value, objective, action_space, history):
                self.called = True
                return Plan([7], [state], 0.0)

        fallback = _Fallback()
        planner = RulePlanner(
            FixedGoal(
                np.asarray([2.0]), level=1,
                context={"stage": 0},
            ),
            bank,
            RuleSelector(),
            fallback=fallback,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), None, None,
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.actions, [1, 1])
        np.testing.assert_allclose(plan.states[0].as_array(), [1.0])
        np.testing.assert_allclose(plan.states[1].as_array(), [2.0])
        self.assertFalse(fallback.called)
        self.assertEqual(int(stage.support), 0)

    def test_rule_planner_accepts_a_stage_plan_before_the_final_goal(self):
        bank = RuleBank()
        frame = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        bank.compose(
            (frame.id,), level=1, condition=AlwaysCondition(),
            effect=RuleEffect(target=np.asarray([1.0]), duration=1),
        )
        class _Fallback:
            def __init__(self):
                self.called = False

            def plan(self, state, world, value, objective, action_space, history):
                self.called = True
                return Plan([7], [state], 0.0)

        fallback = _Fallback()
        planner = RulePlanner(
            FixedGoal(np.asarray([2.0]), level=1), bank,
            RuleSelector(), fallback=fallback,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), None, None,
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.actions, [1])
        self.assertFalse(fallback.called)

    def test_rule_planner_falls_back_when_no_rule_matches(self):
        bank = RuleBank()
        class _Fallback:
            def __init__(self):
                self.called = False

            def plan(self, state, world, value, objective, action_space, history):
                self.called = True
                return Plan([7], [state], 0.0)

        fallback = _Fallback()
        planner = RulePlanner(
            FixedGoal(np.asarray([2.0]), level=1),
            bank,
            RuleSelector(),
            fallback=fallback,
        )
        state = State(np.asarray([0.0]))
        plan = planner.plan(
            state, None, None, ScalarObjective(0.9), (0, 1),
            np.zeros(0),
        )
        self.assertTrue(fallback.called)
        self.assertEqual(plan.actions, [7])

    def test_rule_planner_is_goal_conditioned(self):
        bank = RuleBank()
        right = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([1.0])),
            action=1, support=5, successes=5.0,
        ))
        left = bank.add(Rule(
            level=0, condition=AlwaysCondition(),
            effect=RuleEffect(delta=np.asarray([-1.0])),
            action=0, support=5, successes=5.0,
        ))
        state = State(np.asarray([0.0]))
        right_plan = RulePlanner(
            FixedGoal(np.asarray([1.0]), level=0), bank, RuleSelector(),
        ).plan(
            state, None, None, ScalarObjective(0.9), (0, 1),
            np.zeros(0),
        )
        left_plan = RulePlanner(
            FixedGoal(np.asarray([-1.0]), level=0), bank, RuleSelector(),
        ).plan(
            state, None, None, ScalarObjective(0.9), (0, 1),
            np.zeros(0),
        )
        self.assertEqual(right_plan.actions, [right.action])
        self.assertEqual(left_plan.actions, [left.action])


class ArchitectureNodeTests(unittest.TestCase):
    def _point_mass_bank(self):
        return NodeBank([
            Node(
                id=0, name="position", kind="observed",
                start=0, stop=1, observed=True,
            ),
            Node(
                id=1, name="velocity", kind="latent",
                start=1, stop=2, observed=False,
            ),
        ])

    def test_state_node_metadata_roundtrip(self):
        state = State(
            np.asarray([0.5, -0.2]),
            node_ids=np.asarray([0, 1]),
            observed_mask=np.asarray([True, False]),
        )
        self.assertEqual(state.node_ids.tolist(), [0, 1])
        self.assertEqual(state.observed_mask.tolist(), [True, False])
        self.assertEqual(state.dim, 2)
        with self.assertRaises(ValueError):
            State(
                np.asarray([0.5, -0.2]),
                node_ids=np.asarray([0]),
                observed_mask=np.asarray([True, False]),
            )

    def test_node_kind_and_observed_must_agree(self):
        with self.assertRaises(ValueError):
            Node(
                id=0, name="bad", kind="latent",
                start=0, stop=1, observed=True,
            )
        with self.assertRaises(ValueError):
            Node(
                id=0, name="bad", kind="observed",
                start=0, stop=1, observed=False,
            )

    def test_node_bank_annotates_the_flat_state(self):
        bank = self._point_mass_bank()
        state = bank.annotate(State(np.asarray([0.5, -0.2])))
        self.assertEqual(state.node_ids.tolist(), [0, 1])
        self.assertEqual(state.observed_mask.tolist(), [True, False])
        self.assertEqual(bank.summary()["observed_dim"], 1)
        self.assertEqual(bank.summary()["latent_dim"], 1)
        self.assertEqual(bank.node_for(0).name, "position")

    def test_slot_node_bank_fixed_dim_and_active_mask(self):
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=2,
            kinds=["observed", "latent", "latent"],
        )
        self.assertEqual(bank.dim, 3)
        self.assertEqual(bank.active_count, 2)
        state = bank.annotate(State(np.asarray([1.0, 2.0, 9.0])))
        self.assertEqual(state.dim, 3)
        self.assertEqual(state.node_ids.tolist(), [0, 1, -1])
        self.assertEqual(
            state.observed_mask.tolist(), [True, False, False],
        )
        self.assertEqual(float(state.as_array()[2]), 0.0)

        extra = bank.activate(2, name="extra", kind="observed")
        self.assertTrue(extra.active)
        state = bank.annotate(State(np.asarray([1.0, 2.0, 3.0])))
        self.assertEqual(state.node_ids.tolist(), [0, 1, 2])
        self.assertEqual(
            state.observed_mask.tolist(), [True, False, True],
        )
        self.assertEqual(float(state.as_array()[2]), 3.0)

        self.assertTrue(bank.deactivate(1))
        state = bank.annotate(State(np.asarray([1.0, 2.0, 3.0])))
        self.assertEqual(state.node_ids.tolist(), [0, -1, 2])
        self.assertEqual(float(state.as_array()[1]), 0.0)
        self.assertEqual([node.id for node in bank.nodes], [0, 2])
        self.assertEqual(
            [node.id for node in bank.feature_nodes], [0, 1, 2],
        )
        self.assertEqual(bank.grow(kind="latent").id, 1)
        self.assertEqual(bank.active_count, 3)
        self.assertIsNone(bank.grow(kind="latent"))

    def test_slot_candidate_with_no_active_nodes_is_nonredundant(self):
        bank = SlotNodeBank(
            max_nodes=1,
            slot_dim=1,
            active=[],
            kinds=["observed"],
        )
        for index in range(30):
            bank.track_candidates(State(np.asarray([float(index % 2)])))
        stats = bank.candidate_stats()
        self.assertGreater(stats[0]["diff_variance"], 0.1)
        node = bank.grow_best(
            min_count=10, min_variance=0.01, min_diff=0.01,
        )
        self.assertIsNotNone(node)
        self.assertEqual(node.id, 0)

    def test_slot_node_bank_grows_on_unique_candidate_variance(self):
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=1,
            kinds=["observed", "latent", "latent"],
        )
        for index in range(30):
            bank.track_candidates(State(np.asarray([
                0.0, float(index % 2), 0.0,
            ])))
        stats = bank.candidate_stats()
        self.assertEqual(stats[0]["slot"], 1)
        self.assertGreater(stats[0]["variance"], 0.1)
        self.assertGreater(stats[0]["diff_variance"], 0.1)
        node = bank.grow_best(
            min_count=10, min_variance=0.01, min_diff=0.01,
        )
        self.assertIsNotNone(node)
        self.assertEqual(node.id, 1)
        self.assertEqual(bank.active_count, 2)

    def test_slot_node_bank_rejects_redundant_candidate(self):
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=1,
            kinds=["observed", "latent", "latent"],
        )
        for index in range(30):
            value = float(index % 2)
            bank.track_candidates(State(np.asarray([value, value, 0.0])))
        stats = bank.candidate_stats()
        self.assertGreater(stats[0]["variance"], 0.1)
        self.assertLess(stats[0]["diff_variance"], 1e-6)
        self.assertIsNone(bank.grow_best(
            min_count=10, min_variance=0.01, min_diff=0.01,
        ))

    def test_slot_annotate_is_side_effect_free(self):
        bank = SlotNodeBank(
            max_nodes=2,
            slot_dim=1,
            active=1,
            kinds=["observed", "latent"],
        )
        for index in range(30):
            bank.annotate(State(np.asarray([0.0, float(index % 2)])))
        stats = bank.candidate_stats()
        self.assertEqual(int(stats[0]["count"]), 0)
        self.assertEqual(float(stats[0]["variance"]), 0.0)

        bank.track_candidates(State(np.asarray([0.0, 1.0])))
        bank.track_candidates(State(np.asarray([0.0, 0.0])))
        stats = bank.candidate_stats()
        self.assertEqual(int(stats[0]["count"]), 2)
        self.assertGreater(float(stats[0]["variance"]), 0.0)

    def test_evaluate_does_not_update_slot_candidate_stats(self):
        config = SystemConfig(
            rounds=1, steps_per_round=20, max_episode_steps=3,
            horizon=2, epsilon=0.3, seed=0,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4, active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, history=3), quadratic=True,
            node_bank=bank,
        )
        system.collect_round()
        before = [
            int(item["count"]) for item in bank.candidate_stats()
        ]
        system.evaluate(worlds=2)
        after = [
            int(item["count"]) for item in bank.candidate_stats()
        ]
        self.assertEqual(before, after)

    def test_training_encoding_counts_each_state_sample_once(self):
        config = SystemConfig(
            rounds=1, steps_per_round=12, max_episode_steps=3,
            horizon=2, epsilon=0.3, seed=0,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4, active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, history=3), quadratic=True,
            node_bank=bank,
        )
        transitions = system.collect_round()
        system.begin_training_round()
        encode = lambda: system.encode_transitions(
            transitions, observe_regions=False, observe_edges=False,
            track_candidates=True,
        )
        encode()
        first = [int(item["count"]) for item in bank.candidate_stats()]
        self.assertEqual(first, [2 * len(transitions)] * 3)
        encode()
        second = [int(item["count"]) for item in bank.candidate_stats()]
        self.assertEqual(second, first)

        system.begin_training_round()
        encode()
        third = [int(item["count"]) for item in bank.candidate_stats()]
        self.assertEqual(third, [4 * len(transitions)] * 3)

    def test_growth_gate_and_fit_share_one_candidate_pass(self):
        config = SystemConfig(
            rounds=1, steps_per_round=12, max_episode_steps=3,
            horizon=2, epsilon=0.3, seed=0,
            slot_growth=True, slot_gate=False,
            slot_growth_min_count=10 ** 9,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4, active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, history=3), quadratic=True,
            node_bank=bank,
        )
        transitions = system.collect_round()
        system.begin_training_round()
        self.assertIsNone(system.grow_slots(transitions))
        system.fit(transitions)
        counts = [int(item["count"]) for item in bank.candidate_stats()]
        self.assertEqual(counts, [2 * len(transitions)] * 3)

    def test_slot_utility_gate_accepts_predictive_and_rejects_noise(self):
        def rows(predictive):
            rng = np.random.RandomState(3)
            result = []
            for episode in range(24):
                for step in range(8):
                    x = float(rng.uniform(-1.0, 1.0))
                    y = 1.0 if rng.rand() > 0.5 else -1.0
                    action = int(rng.randint(2))
                    reward = (
                        1.0
                        if predictive and action == 1 and y > 0.0
                        else 0.0
                    )
                    raw = np.asarray([x, y])
                    state = State(
                        np.asarray([x, 0.0]),
                        info={"_slot_raw": raw},
                    )
                    result.append(StateTransition(
                        state=state,
                        action=action,
                        next_state=state,
                        signal=Signal(dopamine=reward),
                        episode=episode,
                        step=step,
                    ))
            return result

        bank = SlotNodeBank(
            max_nodes=2,
            slot_dim=1,
            active=1,
            kinds=["observed", "latent"],
        )
        gate = SlotUtilityGate(min_gain=0.1)
        # Reward-only evidence is available to explicit diagnostics, never
        # the default structural slot probe.
        self.assertFalse(gate.evaluate(bank, 1, rows(True))["accepted"])
        predictive = gate.evaluate(bank, 1, rows(True), target="reward")
        self.assertTrue(predictive["accepted"])
        self.assertGreater(float(predictive["gain"]), 0.1)
        noise = gate.evaluate(bank, 1, rows(False), target="reward")
        self.assertFalse(noise["accepted"])

    def test_slot_gate_fits_on_train_episodes_and_scores_heldout_episodes(self):
        bank = SlotNodeBank(
            max_nodes=2, slot_dim=1, active=1,
            kinds=["observed", "latent"],
        )
        rows = []
        for episode in range(8):
            for step in range(20):
                y = 1.0 if step % 2 else -1.0
                action = step % 2
                reward = (
                    float(action == 1 and y > 0.0)
                    if episode >= 6 else 0.0
                )
                state = State(
                    np.asarray([0.0]),
                    info={"_slot_raw": np.asarray([0.0, y])},
                )
                rows.append(StateTransition(
                    state=state, action=action, next_state=state,
                    signal=Signal(dopamine=reward),
                    episode=episode, step=step,
                ))
        result = SlotUtilityGate(
            min_gain=0.1, validation_fraction=0.25,
        ).evaluate(bank, 1, rows, target="reward")
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(
            float(result["candidate_mse"]), float(result["base_mse"]),
            places=8,
        )

    def test_slot_control_uses_only_collected_episodes(self):
        seed_base = 23_000
        config = SystemConfig(
            rounds=1, steps_per_round=120, max_episode_steps=3,
            horizon=2, seed=0, slot_growth=True, slot_gate=True,
            slot_gate_mode="control", slot_control_worlds=2,
            slot_control_seed_base=seed_base,
            slot_control_max_group=1,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4, active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, history=3), quadratic=True,
            node_bank=bank,
        )
        transitions = system.collect_round()
        def unexpected(*args, **kwargs):
            self.fail("slot growth must not query another environment")

        system.evaluate = system.env_factory = unexpected
        system.grow_slots(transitions)
        self.assertEqual(system.last_growth["selection"], "heldout_episodes")
        self.assertEqual(system.last_growth["control_worlds"], 0)

    def test_slot_control_refits_only_the_selected_layout(self):
        config = SystemConfig(
            rounds=1, steps_per_round=300, max_episode_steps=3,
            horizon=2, epsilon=0.5, slot_control_worlds=5,
            multi_step_planner=True,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4, active=[0], kinds=["observed"] + ["latent"] * 3,
        )
        system = build_slot_growth_system(
            CueWalk, config, memory=WindowMemory(4, history=3), node_bank=bank,
            feature_map="rbf", termination=True,
        )
        rows = system.collect_round()
        system.fit(rows)
        original_models = system.world, system.value, system.termination
        initial_weights = {k: v.copy() for k, v in system.termination.weights.items()}
        system.evaluate = lambda *a, **kw: self.fail("unexpected rollout")
        system.grow_slots(rows)
        self.assertGreater(len(bank.nodes), 1)
        self.assertEqual((system.world, system.value, system.termination), original_models)
        head = system.termination
        self.assertIs(system.planner.termination, head)
        for horizon, weights in initial_weights.items():
            np.testing.assert_array_equal(head.weights[horizon], weights)
        system.fit(rows)
        encoded = system.encode_transitions(rows, observe_regions=False, observe_edges=False)
        expected = TerminationModel(head.state_dim, head.action_space, horizons=head.horizons)
        expected.fit(encoded)
        for horizon in expected.weights:
            np.testing.assert_allclose(head.weights[horizon], expected.weights[horizon])

    def test_slot_node_bank_errors_and_regions_follow_active_slots(self):
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=1,
            kinds=["observed", "latent", "latent"],
            region_growth=True,
            max_per_node=2,
            birth_distance=0.5,
            birth_error=0.05,
            min_count=1,
            birth_cooldown=1,
        )
        predicted = State(np.asarray([0.0, 0.0, 0.0]))
        actual = State(np.asarray([1.0, 2.0, 3.0]))
        errors = bank.errors(predicted, actual)
        self.assertEqual(errors.shape, (1,))
        self.assertAlmostEqual(float(errors[0]), 1.0)

        bank.activate(1, kind="latent")
        self.assertIn(1, bank.region_bank.regions)
        errors = bank.errors(predicted, actual)
        self.assertEqual(errors.shape, (2,))
        self.assertAlmostEqual(float(errors[1]), 2.0)
        state = bank.annotate(State(np.asarray([1.0, 2.0, 0.0])))
        bank.observe_regions(state, errors, Signal())
        self.assertGreater(
            len(bank.region_bank.regions[0]) + len(
                bank.region_bank.regions[1]
            ),
            0,
        )

        bank.deactivate(1)
        self.assertNotIn(1, bank.region_bank.regions)
        self.assertEqual(bank.errors(predicted, actual).shape, (1,))

    def test_slot_node_feature_map_keeps_fixed_width(self):
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=2,
            kinds=["observed", "latent", "latent"],
        )
        feature_map = NodeFeatureMap(
            bank, edge_bank=EdgeBank(), include_rbf=False,
            normalize=False,
        )
        dim = feature_map.dim
        state = bank.annotate(State(np.asarray([1.0, 2.0, 3.0])))
        self.assertEqual(feature_map.transform(state).shape, (dim,))
        bank.activate(2, kind="observed")
        self.assertEqual(feature_map.dim, dim)
        vector = feature_map.transform(state)
        self.assertEqual(vector.shape, (dim,))
        self.assertTrue(np.all(np.isfinite(vector)))

    def test_system_pads_a_slot_bank_to_its_fixed_dim(self):
        config = SystemConfig(
            rounds=1, steps_per_round=20, max_episode_steps=5,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
        )
        bank = SlotNodeBank(
            max_nodes=3,
            slot_dim=1,
            active=2,
            kinds=["observed", "latent", "latent"],
        )
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config,
            memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
            quadratic=True, ridge=1e-2, inner_iters=2, tau=0.3,
            node_bank=bank,
        )
        state = system.state(np.asarray([0.5]), np.zeros(0))
        self.assertEqual(state.dim, 3)
        self.assertEqual(state.node_ids.tolist(), [0, 1, -1])
        self.assertEqual(float(state.as_array()[2]), 0.0)
        encoded = system.fit(system.collect_round())
        self.assertEqual(encoded[0].state.dim, 3)
        metrics = system.evaluate(worlds=2)
        self.assertTrue(np.isfinite(metrics["mean_return"]))

    def test_system_grows_slots_on_unique_history(self):
        config = SystemConfig(
            rounds=2, steps_per_round=200, max_episode_steps=3,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
            slot_growth=True,
        )
        bank = SlotNodeBank(
            max_nodes=4,
            slot_dim=4,
            active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, 3), quadratic=True,
            node_bank=bank,
        )
        history = system.run()
        self.assertEqual(bank.active_count, 3)
        self.assertEqual([node.id for node in bank.nodes], [0, 2, 3])
        self.assertEqual(history[-1]["active_nodes"], 3)
        self.assertGreaterEqual(history[-1]["success_rate"], 0.9)

    def test_system_control_gate_accepts_complementary_slots(self):
        config = SystemConfig(
            rounds=2, steps_per_round=200, max_episode_steps=3,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
            slot_growth=True, slot_gate=True,
            slot_gate_mode="control",
        )
        bank = SlotNodeBank(
            max_nodes=4,
            slot_dim=4,
            active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_reference_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, 3), quadratic=True,
            node_bank=bank,
        )
        history = system.run()
        self.assertEqual([node.id for node in bank.nodes], [0, 2, 3])
        self.assertEqual(system.last_growth["accepted"], [2, 3])
        self.assertGreaterEqual(history[-1]["success_rate"], 0.9)

    def test_node_feature_map_refits_rbf_when_a_slot_activates(self):
        bank = SlotNodeBank(
            max_nodes=2,
            slot_dim=1,
            active=[0],
            kinds=["observed", "latent"],
        )
        feature_map = NodeFeatureMap(
            bank, include_rbf=True, normalize=False, rbf_centers=8,
        )
        rows = [
            StateTransition(
                state=State(np.asarray([float(index), 0.0])),
                action=0,
                next_state=State(np.asarray([float(index), 0.0])),
                signal=Signal(),
                episode=0,
                step=index,
            )
            for index in range(12)
        ]
        feature_map.fit(rows)
        before = feature_map.rbf.centers.copy()
        bank.activate(1, kind="latent")
        rows = [
            StateTransition(
                state=State(np.asarray([float(index), float(index % 3)])),
                action=0,
                next_state=State(np.asarray([
                    float(index), float(index % 3),
                ])),
                signal=Signal(),
                episode=0,
                step=index,
            )
            for index in range(24)
        ]
        feature_map.fit(rows)
        after = feature_map.rbf.centers
        self.assertIsNotNone(after)
        self.assertFalse(np.allclose(before, after))

    def test_fitted_q_refits_rbf_on_request(self):
        feature_map = RBFFeatureMap(n_centers=8)
        value = FittedQ(
            2, (0, 1), feature_map=feature_map, inner_iters=2,
        )
        def rows(offset):
            return [
                StateTransition(
                    state=State(np.asarray([
                        float(index) + offset, float(index % 2),
                    ])),
                    action=index % 2,
                    next_state=State(np.asarray([
                        float(index) + offset, float(index % 2),
                    ])),
                    signal=Signal(),
                    episode=0,
                    step=index,
                )
                for index in range(20)
            ]
        value.fit(rows(0.0))
        before = value.feature_map.centers.copy()
        value.request_feature_refit()
        value.fit(rows(10.0))
        self.assertFalse(np.allclose(before, value.feature_map.centers))

        fresh = FittedQ(
            2, (0, 1),
            feature_map=RBFFeatureMap(n_centers=8),
            inner_iters=2,
        )
        fresh.fit(rows(10.0))
        for reused, initialized in zip(value.weights, fresh.weights):
            self.assertTrue(np.allclose(reused, initialized, atol=1e-10))

    def test_rbf_slot_profile_grows_and_keeps_control(self):
        config = SystemConfig(
            rounds=3, steps_per_round=300, max_episode_steps=3,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
            slot_control_worlds=5,
        )
        bank = SlotNodeBank(
            max_nodes=4,
            slot_dim=4,
            active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_slot_growth_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, 3), node_bank=bank,
            feature_map="rbf",
        )
        history = system.run()
        active = [node.id for node in bank.nodes]
        self.assertIn(2, active)
        self.assertNotIn(1, active)
        self.assertGreaterEqual(history[-1]["success_rate"], 0.9)

    def test_slot_growth_profile_is_opt_in(self):
        config = SystemConfig(
            rounds=1, steps_per_round=10, max_episode_steps=3,
            horizon=2, seed=0,
        )
        bank = SlotNodeBank(
            max_nodes=4,
            slot_dim=4,
            active=[0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        system = build_slot_growth_system(
            lambda seed: CueWalk(seed=seed), config,
            memory=WindowMemory(4, 3), node_bank=bank,
        )
        self.assertTrue(system.config.slot_growth)
        self.assertTrue(system.config.slot_gate)
        self.assertFalse(system.config.slot_post_validate)
        self.assertEqual(system.config.slot_gate_mode, "control")

    def test_belief_filter_uses_observed_mask(self):
        memory = BeliefFilter(
            2, 1, gain=1.0, alpha=1.0,
            observed_mask=np.asarray([True, False, True]),
        )
        memory.update(np.asarray([1.0, 3.0]))
        predicted = State(
            np.asarray([1.0, 2.0, 3.0]),
            node_ids=np.asarray([0, 1, 2]),
            observed_mask=np.asarray([True, False, True]),
        )
        memory.correct(predicted, np.asarray([1.5, 3.5]))
        self.assertAlmostEqual(float(memory.vector()[0]), 0.5, places=6)

    def test_node_regions_birth_and_protect_terminal(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="state", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            max_per_node=2,
            birth_distance=0.1,
            birth_error=0.01,
            min_count=1,
            birth_cooldown=1,
        )
        bank.observe_regions(
            State(np.asarray([0.0])), np.asarray([0.5]), Signal(),
        )
        bank.observe_regions(
            State(np.asarray([1.0])), np.asarray([0.5]), Signal(),
        )
        bank.observe_regions(
            State(np.asarray([1.0])), np.asarray([0.5]),
            Signal(pain=1.0, done=True),
        )
        for value in (2.0, 3.0, 4.0):
            bank.observe_regions(
                State(np.asarray([value])), np.asarray([0.5]), Signal(),
            )
        summary = bank.summary()["regions"]
        self.assertGreater(summary["region_births"], 1)
        self.assertGreater(summary["region_prunes"], 0)
        self.assertGreaterEqual(summary["terminal_regions"], 1)
        self.assertLessEqual(summary["terminal_regions"], 2)
        self.assertLessEqual(summary["regions"][0], 2)

    def test_terminal_protection_never_spins_at_capacity(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="state", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            max_per_node=2,
            birth_distance=0.01,
            birth_error=0.0,
            min_count=1,
        )
        for value in (0.0, 1.0, 2.0, 3.0, 4.0):
            bank.observe_regions(
                State(np.asarray([value])), np.asarray([0.5]),
                Signal(pain=1.0, done=True),
            )
        summary = bank.summary()["regions"]
        self.assertGreaterEqual(summary["terminal_regions"], 2)
        self.assertLessEqual(summary["terminal_regions"], 2)
        self.assertLessEqual(summary["regions"][0], 2)

    def test_adaptive_regions_split_and_stay_bounded(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="state", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            region_adaptive=True,
            region_options=dict(
                split_min_count=4,
                split_spread=0.1,
                merge_distance=0.01,
            ),
            max_per_node=4,
            max_terminal=1,
            birth_distance=0.5,
            birth_error=0.05,
            min_count=2,
            birth_cooldown=1,
        )
        for index in range(60):
            bank.observe_regions(
                State(np.asarray([float(index % 12) / 3.0])),
                np.asarray([0.5]),
                Signal(),
            )
        summary = bank.summary()["regions"]
        self.assertTrue(summary["adaptive"])
        self.assertGreater(summary["splits"], 0)
        self.assertLessEqual(summary["regions"][0], 4)
        for region in bank.region_bank.regions[0]:
            self.assertTrue(np.all(np.isfinite(region.center)))

    def test_adaptive_terminal_protection_requires_evidence(self):
        def make_bank():
            return NodeBank(
                [
                    Node(
                        id=0, name="state", kind="observed",
                        start=0, stop=1, observed=True,
                    )
                ],
                region_growth=True,
                region_adaptive=True,
                region_options=dict(
                    terminal_min_hits=2,
                    terminal_min_rate=0.5,
                ),
                max_per_node=4,
                max_terminal=1,
                birth_distance=0.5,
                birth_error=0.05,
                min_count=2,
                birth_cooldown=1,
            )

        bank = make_bank()
        bank.observe_regions(
            State(np.asarray([0.0])), np.asarray([0.1]),
            Signal(done=True),
        )
        for _ in range(10):
            bank.observe_regions(
                State(np.asarray([0.0])), np.asarray([0.1]), Signal(),
            )
        summary = bank.summary()["regions"]
        self.assertEqual(summary["terminal_hits"], 1)
        self.assertEqual(summary["protected_terminal_regions"], 0)

        bank = make_bank()
        for _ in range(2):
            bank.observe_regions(
                State(np.asarray([0.0])), np.asarray([0.1]),
                Signal(done=True),
            )
        summary = bank.summary()["regions"]
        self.assertEqual(summary["terminal_hits"], 2)
        self.assertEqual(summary["protected_terminal_regions"], 1)

    def test_adaptive_regions_merge_close_centers(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="state", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            region_adaptive=True,
            region_options=dict(
                split_min_count=100,
                merge_distance=0.6,
            ),
            max_per_node=4,
            max_terminal=1,
            birth_distance=0.2,
            birth_error=0.01,
            min_count=2,
            birth_cooldown=1,
        )
        for value in (0.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5):
            bank.observe_regions(
                State(np.asarray([value])), np.asarray([0.5]), Signal(),
            )
        summary = bank.summary()["regions"]
        self.assertGreater(summary["merges"], 0)
        self.assertLessEqual(summary["regions"][0], 2)

    def test_terminal_hits_counted_once_per_observation(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="state", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            max_per_node=4,
            max_terminal=2,
            birth_distance=0.1,
            birth_error=0.01,
            min_count=1,
            birth_cooldown=1,
        )
        bank.observe_regions(
            State(np.asarray([0.0])), np.asarray([1.0]),
            Signal(done=True),
        )
        bank.observe_regions(
            State(np.asarray([1.0])), np.asarray([1.0]),
            Signal(done=True),
        )
        summary = bank.summary()["regions"]
        self.assertGreaterEqual(summary["region_births"], 2)
        self.assertEqual(summary["terminal_hits"], 2)

    def test_edge_bank_drops_edges_for_pruned_regions(self):
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, region=1, delta=np.asarray([0.1]),
        )
        edges.observe_transition(
            0, 0, action=0, region=2, delta=np.asarray([0.2]),
        )
        edges.observe_transition(
            0, 1, action=0, region=2, delta=np.asarray([0.3]),
        )
        edges.observe_association(0, 1)
        removed = edges.retain_regions({2})
        self.assertEqual(removed, 1)
        summary = edges.summary()
        self.assertEqual(summary["by_kind"].get("action"), 2)
        self.assertEqual(summary["by_kind"].get("association"), 1)
        group = {
            edge.target: edge
            for edge in edges.edges_of("action", source=0)
        }
        self.assertEqual(group[0].region, 2)
        self.assertAlmostEqual(group[0].weight, 0.5, places=6)
        self.assertAlmostEqual(group[1].weight, 0.5, places=6)

    def test_edge_bank_reset_clears_edges_and_dedup(self):
        edges = EdgeBank()
        edges.observe_state_transition(
            self._point_mass_bank(),
            State(np.asarray([0.0, 0.0])),
            State(np.asarray([0.1, 0.2])),
            1,
            Signal(),
            key=(0, 0),
        )
        self.assertGreater(edges.summary()["edges"], 0)
        removed = edges.reset()
        self.assertGreater(removed, 0)
        self.assertEqual(edges.summary()["edges"], 0)
        edges.observe_state_transition(
            self._point_mass_bank(),
            State(np.asarray([0.0, 0.0])),
            State(np.asarray([0.1, 0.2])),
            1,
            Signal(),
            key=(0, 0),
        )
        self.assertGreater(edges.summary()["edges"], 0)

    def test_fit_can_refresh_edges_from_the_current_replay(self):
        class _CountingEdges(EdgeBank):
            def __init__(self):
                super().__init__()
                self.resets = 0

            def reset(self):
                self.resets += 1
                return super().reset()

        config = SystemConfig(
            rounds=2, steps_per_round=40, max_episode_steps=10,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
            edge_refresh=True,
        )
        edges = _CountingEdges()
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config,
            memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
            quadratic=True, ridge=1e-2, inner_iters=2, tau=0.3,
            node_bank=self._point_mass_bank(), edge_bank=edges,
        )
        system.fit(system.collect_round())
        system.fit(system.collect_round())
        self.assertEqual(edges.resets, 2)
        self.assertGreater(edges.summary()["edges"], 0)

    def test_edge_bank_typed_support_and_probability(self):
        edges = EdgeBank()
        edges.observe_association(0, 1)
        edges.observe_association(1, 0)
        association = edges.edges_of("association")[0]
        self.assertEqual(association.support, 2)
        self.assertAlmostEqual(association.weight, 2.0 / 3.0, places=6)

        edges.observe_transition(0, 1, action=0)
        edges.observe_transition(0, 1, action=0)
        edges.observe_transition(0, 2, action=0)
        action_edges = {
            edge.target: edge for edge in edges.edges_of("action", source=0)
        }
        self.assertEqual(action_edges[1].support, 2)
        self.assertAlmostEqual(action_edges[1].weight, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(action_edges[2].weight, 1.0 / 3.0, places=6)

    def test_edge_bank_hard_capacity_and_recording_flags(self):
        edges = EdgeBank(max_edges=2)
        for target in (0, 1, 2):
            edges.observe_transition(0, target, action=0)
        self.assertLessEqual(edges.summary()["edges"], 2)

        node_bank = self._point_mass_bank()
        action_only = EdgeBank(
            record_association=False,
            record_transition=False,
            record_action=True,
        )
        action_only.observe_state_transition(
            node_bank,
            State(np.asarray([0.0, 0.0])),
            State(np.asarray([0.1, 0.2])),
            1,
            Signal(),
        )
        by_kind = action_only.summary()["by_kind"]
        self.assertEqual(by_kind.get("action"), 2)
        self.assertNotIn("transition", by_kind)
        self.assertNotIn("association", by_kind)

    def test_edge_bank_state_transition_dedup(self):
        node_bank = self._point_mass_bank()
        edges = EdgeBank()
        state = State(np.asarray([0.0, 0.0]))
        next_state = State(np.asarray([0.1, 0.2]))
        signal = Signal(dopamine=0.5)
        edges.observe_state_transition(
            node_bank, state, next_state, 1, signal, key=(0, 0),
        )
        first = edges.summary()
        self.assertEqual(first["by_kind"]["transition"], 2)
        self.assertEqual(first["by_kind"]["action"], 2)
        self.assertEqual(first["by_kind"]["association"], 1)
        edges.observe_state_transition(
            node_bank, state, next_state, 1, signal, key=(0, 0),
        )
        self.assertEqual(edges.summary()["edges"], first["edges"])
        edges.observe_state_transition(
            node_bank, state, next_state, 1, signal, key=(0, 1),
        )
        transition = edges.edges_of("transition", source=0)[0]
        self.assertEqual(transition.support, 2)
        self.assertIsNotNone(transition.mean_delta)
        self.assertAlmostEqual(float(transition.mean_delta[0]), 0.1)

    def test_eligibility_trace_is_bounded_and_decays(self):
        trace = EligibilityTrace(
            max_items=3, decay=0.5, min_weight=0.2,
        )
        for index in range(4):
            trace.mark(("node", index, 0))
        self.assertEqual(len(trace), 3)
        self.assertNotIn(("node", 0, 0), trace)
        self.assertIn(("node", 3, 0), trace)

        trace.decay()
        self.assertAlmostEqual(trace.weight(("node", 3, 0)), 0.5)
        trace.decay()
        self.assertAlmostEqual(trace.weight(("node", 3, 0)), 0.25)
        trace.decay()
        self.assertNotIn(("node", 3, 0), trace)

    def test_local_correction_leaves_predictable_transition_unchanged(self):
        bank = self._point_mass_bank()
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, lag=1, delta=np.asarray([-1.0]),
        )
        edges.observe_transition(
            0, 1, action=0, lag=1, delta=np.asarray([1.0]),
        )
        learner = LocalTransitionLearner(
            bank, edges, error_threshold=0.1, correction_rate=0.5,
        )
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        prediction = learner.predict(state, 0, real=True)
        actual = bank.annotate(State(np.asarray([0.0, 1.0])))
        result = learner.observe(prediction, actual)

        self.assertEqual(int(result["corrected"]), 0)
        self.assertLess(float(result["error"]), 0.1)
        self_edge = edges.edges_of(
            kind="action", source=0, target=0, action=0,
        )[0]
        cross_edge = edges.edges_of(
            kind="action", source=0, target=1, action=0,
        )[0]
        self.assertEqual(int(self_edge.support), 1)
        self.assertAlmostEqual(float(self_edge.mean_delta[0]), -1.0)
        self.assertEqual(int(cross_edge.support), 1)
        self.assertAlmostEqual(float(cross_edge.mean_delta[0]), 1.0)

    def test_local_correction_normalizes_large_simultaneous_activations(self):
        bank = self._point_mass_bank()
        learner = LocalTransitionLearner(bank, EdgeBank(), error_threshold=0., correction_rate=.5)
        state = bank.annotate(State(np.array([24., -32.])))
        actual = bank.annotate(State(np.array([28., -40.])))
        with np.errstate(over="raise", invalid="raise"):
            for i in range(24):
                learner.observe(learner.predict(state, 0), actual)
                updated = learner.predict(state, 0, real=False)
                np.testing.assert_allclose(actual.as_array() - updated.vector,
                                           np.array([4., -8.]) * .5**(i + 1), atol=1e-12)

    def test_local_correction_keeps_small_signal_gain_and_rejects_nonfinite_errors(self):
        bank = self._point_mass_bank()
        edges = EdgeBank()
        learner = LocalTransitionLearner(bank, edges, error_threshold=0., correction_rate=.5)
        state = bank.annotate(State(np.array([.5, 0.])))
        actual = bank.annotate(State(np.array([.5, 1.])))
        learner.observe(learner.predict(state, 0), actual)
        np.testing.assert_allclose(learner.predict(state, 0, real=False).vector, [.5, .0625])
        prediction = learner.predict(state, 1)
        prediction.vector[0] = np.inf
        with self.assertRaises(ValueError):
            learner.observe(prediction, actual)
        self.assertFalse(edges.edges_of(kind="action", source=0, action=1))

    def test_local_correction_updates_only_eligible_edges(self):
        bank = self._point_mass_bank()
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, lag=1, delta=np.asarray([0.0]),
        )
        edges.observe_transition(
            0, 0, action=1, lag=1, delta=np.asarray([-5.0]),
        )
        edges.observe_transition(
            1, 1, action=0, lag=1, delta=np.asarray([2.0]),
        )
        learner = LocalTransitionLearner(
            bank, edges, error_threshold=0.1, correction_rate=0.5,
        )
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        prediction = learner.predict(state, 0, real=True)
        actual = bank.annotate(State(np.asarray([3.0, 0.0])))
        result = learner.observe(prediction, actual)

        self.assertGreaterEqual(int(result["corrected"]), 1)
        eligible = edges.edges_of(
            kind="action", source=0, target=0, action=0,
        )[0]
        other_action = edges.edges_of(
            kind="action", source=0, target=0, action=1,
        )[0]
        inactive_source = edges.edges_of(
            kind="action", source=1, target=1, action=0,
        )[0]
        self.assertAlmostEqual(float(eligible.mean_delta[0]), 1.0)
        self.assertEqual(int(eligible.support), 2)
        self.assertAlmostEqual(float(other_action.mean_delta[0]), -5.0)
        self.assertEqual(int(other_action.support), 1)
        self.assertAlmostEqual(float(inactive_source.mean_delta[0]), 2.0)
        self.assertEqual(int(inactive_source.support), 1)

    def test_local_prediction_falls_back_by_target(self):
        bank = self._point_mass_bank()
        edges = EdgeBank()
        edges.observe_transition(0, 0, delta=np.asarray([5.0]))
        edges.observe_transition(0, 1, delta=np.asarray([2.0]))
        edges.observe_transition(0, 0, action=1, delta=np.asarray([1.0]))
        learner = LocalTransitionLearner(bank, edges)
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        np.testing.assert_allclose(
            learner.predict(state, 1, real=False).vector, [2.0, 2.0],
        )

    def test_imagined_prediction_does_not_write_trace_or_edges(self):
        bank = self._point_mass_bank()
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, lag=1, delta=np.asarray([-1.0]),
        )
        learner = LocalTransitionLearner(
            bank, edges, error_threshold=0.1, correction_rate=0.5,
        )
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        before = [
            (edge.support, None if edge.mean_delta is None
             else edge.mean_delta.copy())
            for edge in edges.edges.values()
        ]
        for _ in range(5):
            learner.predict(state, 0, real=False)
        self.assertEqual(len(learner.trace), 0)
        after = [
            (edge.support, None if edge.mean_delta is None
             else edge.mean_delta.copy())
            for edge in edges.edges.values()
        ]
        self.assertEqual(len(before), len(after))
        for (support_a, delta_a), (support_b, delta_b) in zip(before, after):
            self.assertEqual(support_a, support_b)
            if delta_a is None:
                self.assertIsNone(delta_b)
            else:
                np.testing.assert_allclose(delta_a, delta_b)

    def test_local_correction_retains_association_evidence_once(self):
        from core.arch.types import Transition

        bank = SlotNodeBank(max_nodes=5, slot_dim=1, active=5, kinds=["observed"] * 5)
        edges = EdgeBank()
        system = build_reference_system(
            lambda seed: LineWalk(length=5, seed=seed),
            SystemConfig(local_error_correction=True),
            node_bank=bank, edge_bank=edges,
        )
        obs, after = np.eye(5)[:2]
        edge = edges.correct_transition(0, 1, "action", action=0, lag=1,
                                        error=np.asarray([1.]), rate=.25)
        row = Transition(obs, 0, after, Signal(), 0, 0)
        system.encode_transitions([row], observe_edges=False)
        self.assertFalse(edges.edges_of("association"))
        for _ in range(2):
            system.encode_transitions([row])
        links = edges.edges_of("association", source=0, target=1)
        self.assertEqual([e.support for e in links], [1])
        self.assertEqual(edges.edges_of("action"), [edge])
        self.assertFalse(edges.edges_of("transition"))
        self.assertEqual(edge.support, 1)
        np.testing.assert_array_equal(edge.mean_delta, [.25])

    def test_system_wires_local_correction_to_real_transitions_only(self):
        config = SystemConfig(
            rounds=1, steps_per_round=12, max_episode_steps=4,
            horizon=2, epsilon=0.3, seed=0,
            local_error_correction=True,
            local_error_threshold=0.0,
            local_error_rate=0.5,
        )
        bank = SlotNodeBank(
            max_nodes=5, slot_dim=1, active=5,
            kinds=["observed"] * 5,
        )
        edges = EdgeBank()
        system = build_reference_system(
            lambda seed: LineWalk(length=5, seed=seed), config,
            node_bank=bank, edge_bank=edges,
        )
        transitions = system.collect_round()
        self.assertTrue(transitions)
        self.assertGreater(edges.summary()["edges"], 0)
        self.assertIsNotNone(system.local_learner)
        self.assertGreaterEqual(system.local_learner.last_error, 0.0)

        before = [
            (edge.support, None if edge.mean_delta is None
             else edge.mean_delta.copy())
            for edge in edges.edges.values()
        ]
        system.evaluate(worlds=1)
        after = [
            (edge.support, None if edge.mean_delta is None
             else edge.mean_delta.copy())
            for edge in edges.edges.values()
        ]
        self.assertEqual(len(before), len(after))
        for (support_a, delta_a), (support_b, delta_b) in zip(before, after):
            self.assertEqual(support_a, support_b)
            if delta_a is None:
                self.assertIsNone(delta_b)
            else:
                np.testing.assert_allclose(delta_a, delta_b)

    def test_feature_gate_suppresses_static_and_random_features(self):
        rng = np.random.RandomState(0)
        rows = []
        for index in range(120):
            x = rng.normal(size=2)
            next_x = np.asarray([2.0 * x[0], rng.normal()])
            rows.append(StateTransition(
                state=State(np.asarray([x[0], x[1], 1.0, 1.0])),
                action=0,
                next_state=State(np.asarray([
                    next_x[0], next_x[1], 1.0, 1.0,
                ])),
                signal=Signal(),
                episode=index // 10,
                step=index % 10,
            ))

        class _Map:
            dim = 4

            def fit(self, transitions):
                pass

            def transform(self, state):
                values = state.as_array()
                return np.asarray([
                    values[0], values[1], 1.0, 1.0,
                ])

        gate = FeatureGate(
            _Map(), protected_from=3,
            threshold=0.5, temperature=0.1,
        )
        gate.fit(rows)
        vector = gate.gate
        self.assertGreater(float(vector[0]), 0.2)
        self.assertLess(float(vector[1]), 0.12)
        self.assertLess(float(vector[2]), 0.1)
        self.assertEqual(float(vector[3]), 1.0)

    def test_edge_bank_records_cross_node_action_edges(self):
        bank = self._point_mass_bank()
        edges = EdgeBank(record_cross=True)
        edges.observe_state_transition(
            bank,
            State(np.asarray([0.0, 0.0])),
            State(np.asarray([0.1, 0.2])),
            1,
            Signal(),
        )
        self.assertEqual(edges.summary()["by_kind"].get("action"), 4)
        forward = edges.edges_of("action", source=1, target=0)[0]
        backward = edges.edges_of("action", source=0, target=1)[0]
        self.assertAlmostEqual(float(forward.mean_delta[0]), 0.1)
        self.assertAlmostEqual(float(backward.mean_delta[0]), 0.2)
        self.assertEqual(forward.region, None)

    def test_edge_aware_planner_prefers_cross_node_delta(self):
        from core.arch import EdgeAwareQPlanner

        bank = self._point_mass_bank()
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, delta=np.asarray([0.0]),
        )
        edges.observe_transition(
            0, 0, action=1, delta=np.asarray([0.0]),
        )
        edges.observe_transition(
            1, 0, action=0, delta=np.asarray([0.0]),
        )
        edges.observe_transition(
            1, 0, action=1, delta=np.asarray([0.5]),
        )

        class _Value:
            def q_values(self, state):
                return (
                    np.asarray([0.0, 10.0])
                    if float(state.as_array()[0]) >= 0.4
                    else np.asarray([1.0, 0.0])
                )

            def intensities(self, state):
                return 0.0, 0.0

        state = State(np.asarray([0.0, 0.0]))
        planner = EdgeAwareQPlanner(
            bank, edges, blend=1.0, prefer_cross=True, shrink=0.0,
        )
        plan = planner.plan(
            state, None, _Value(), ScalarObjective(0.9),
            (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)

        planner = EdgeAwareQPlanner(
            bank, edges, blend=1.0, prefer_cross=False, shrink=0.0,
        )
        plan = planner.plan(
            state, None, _Value(), ScalarObjective(0.9),
            (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 0)

    def test_edge_aware_planner_uses_action_delta(self):
        from core.arch import EdgeAwareQPlanner

        bank = NodeBank([
            Node(
                id=0, name="state", kind="observed",
                start=0, stop=1, observed=True,
            )
        ])
        edges = EdgeBank()
        edges.observe_transition(
            0, 0, action=0, delta=np.asarray([0.0]),
            outcome={"pain": 0.0, "dopamine": 0.0},
        )
        edges.observe_transition(
            0, 0, action=1, delta=np.asarray([1.0]),
            outcome={"pain": 0.0, "dopamine": 1.0},
        )

        class _Value:
            def q_values(self, state):
                return (
                    np.asarray([0.0, 10.0])
                    if float(state.as_array()[0]) >= 0.5
                    else np.asarray([1.0, 0.0])
                )

            def intensities(self, state):
                return 0.0, 0.0

        planner = EdgeAwareQPlanner(
            bank, edges, blend=1.0, risk_weight=0.0,
            outcome_weight=1.0,
        )
        plan = planner.plan(
            State(np.asarray([0.0])), None, _Value(),
            ScalarObjective(0.9), (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)

    def test_node_feature_map_shape_and_edges(self):
        bank = NodeBank(
            [
                Node(
                    id=0, name="position", kind="observed",
                    start=0, stop=1, observed=True,
                ),
                Node(
                    id=1, name="velocity", kind="latent",
                    start=1, stop=2, observed=False,
                ),
            ],
            region_growth=True,
            max_per_node=4,
            birth_distance=0.1,
            birth_error=0.01,
            min_count=1,
            birth_cooldown=1,
        )
        edges = EdgeBank()
        edges.observe_state_transition(
            bank,
            State(np.asarray([1.0, 0.0])),
            State(np.asarray([0.9, -0.1])),
            1,
            Signal(),
        )
        feature_map = NodeFeatureMap(
            bank, edge_bank=edges, include_rbf=True, normalize=False,
        )
        state = State(np.asarray([1.0, 0.0]))
        next_state = State(np.asarray([0.9, -0.1]))
        rows = [StateTransition(
            state=state, action=1, next_state=next_state,
            signal=Signal(),
        )]
        feature_map.fit(rows)
        vector = feature_map.transform(state)
        self.assertEqual(vector.shape, (feature_map.dim,))
        self.assertTrue(np.all(np.isfinite(vector)))

    def test_fitted_q_runs_with_node_feature_map(self):
        config = SystemConfig(
            rounds=1, steps_per_round=50, max_episode_steps=10,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
        )
        bank = self._point_mass_bank()
        edges = EdgeBank()
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config,
            memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
            quadratic=True, ridge=1e-2, inner_iters=2, tau=0.3,
            feature_map="node", node_bank=bank, edge_bank=edges,
            node_include_rbf=True, node_normalize=False,
        )
        encoded = system.fit(system.collect_round())
        q_values = system.value.q_values(encoded[0].state)
        self.assertEqual(q_values.shape, (3,))
        self.assertTrue(np.all(np.isfinite(q_values)))

    def test_non_predictive_memory_skips_region_growth(self):
        config = SystemConfig(
            rounds=1, steps_per_round=50, max_episode_steps=10,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=0,
        )
        bank = NodeBank(
            [
                Node(
                    id=0, name="position", kind="observed",
                    start=0, stop=1, observed=True,
                )
            ],
            region_growth=True,
            max_per_node=2,
            birth_distance=0.1,
            birth_error=0.01,
            min_count=1,
        )
        system = build_reference_system(
            lambda seed: PointMass(seed=seed), config,
            memory=NullMemory(), node_bank=bank,
        )
        system.fit(system.collect_round())
        summary = bank.summary()["regions"]
        self.assertEqual(summary["region_births"], 0)
        self.assertEqual(summary["regions"][0], 0)

    def test_node_aware_point_mass_keeps_belief_and_reports_node_error(self):
        config = SystemConfig(
            rounds=2, steps_per_round=300, max_episode_steps=30,
            horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=0,
        )
        memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
        edges = EdgeBank()
        system = build_reference_q_system(
            lambda seed: PointMass(seed=seed), config, memory=memory,
            quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
            node_bank=self._point_mass_bank(), edge_bank=edges,
        )
        encoded = system.fit(system.collect_round())
        self.assertEqual(encoded[0].state.node_ids.tolist(), [0, 1])
        self.assertEqual(
            encoded[0].state.observed_mask.tolist(), [True, False],
        )
        self.assertEqual(encoded[0].node_error.size, 2)
        self.assertGreater(edges.summary()["edges"], 0)
        metrics = system.evaluate(worlds=4)
        self.assertLess(metrics["mean_prediction_error"], 0.02)
        state = system.state(np.asarray([0.5]), np.zeros(0))
        self.assertEqual(state.node_ids.tolist(), [0, 1])
        self.assertEqual(state.observed_mask.tolist(), [True, False])


class FailurePreservingReplayTests(unittest.TestCase):
    def test_retains_terminal_pain_tails_without_duplicates_under_capacity(self) -> None:
        from core.arch.loop import FailurePreservingReplay
        from core.arch.types import Signal, Transition

        buf = FailurePreservingReplay(
            replay_size=20, failure_fraction=0.25, tail_steps=4, seed=0,
        )
        # Episode 0 fails with 6 steps -> keeps last 4 steps
        ep0 = [
            Transition(
                obs=np.array([float(s)]),
                action=0,
                next_obs=np.array([float(s + 1)]),
                signal=Signal(pain=1.0 if s == 5 else 0.0, dopamine=1.0, done=(s == 5)),
                episode=0,
                step=s,
            )
            for s in range(6)
        ]
        out1 = buf.update(ep0)
        self.assertEqual(len(out1), 6)

        # Feed 30 clean steps from episodes 1..3 -> exceeds total_cap=20
        clean = [
            Transition(
                obs=np.array([0.0]),
                action=0,
                next_obs=np.array([0.0]),
                signal=Signal(pain=0.0, dopamine=1.0, done=False),
                episode=1 + s // 10,
                step=s % 10,
            )
            for s in range(30)
        ]
        out2 = buf.update(clean)
        self.assertEqual(len(out2), 20)
        keys = [(int(r.episode), int(r.step)) for r in out2]
        self.assertEqual(len(keys), len(set(keys)))
        ep0_steps = sorted(int(r.step) for r in out2 if int(r.episode) == 0)
        self.assertEqual(ep0_steps, [2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()


