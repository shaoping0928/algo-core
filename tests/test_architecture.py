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
    CueWalk,
    LineWalk,
    NullMemory,
    State,
    SystemConfig,
    WindowMemory,
    build_reference_q_system,
    build_reference_system,
)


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
            quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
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


if __name__ == "__main__":
    unittest.main()
