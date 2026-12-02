"""Cross-task adapter and multi-action/sparse-reward integration tests."""
from __future__ import annotations

import unittest
import numpy as np


class _MockDiscreteSpace:
    def __init__(self, n: int):
        self.n = int(n)


class _MockGym3ActionEnv:
    """Minimal Gymnasium-like 3-action env for testing GymnasiumLagWrapper."""

    def __init__(self):
        self.action_space = _MockDiscreteSpace(3)
        self.x = 0.0
        self.steps = 0

    def reset(self, seed=None):
        del seed
        self.x = 0.0
        self.steps = 0
        return np.array([self.x, 0.0], dtype=np.float32), {}

    def step(self, action: int):
        self.x += float(action - 1) * 0.25
        self.steps += 1
        terminated = abs(self.x) >= 1.0
        truncated = self.steps >= 30
        reward = -1.0 if terminated else 1.0
        return np.array([self.x, float(action - 1)], dtype=np.float32), reward, terminated, truncated, {}


class CrossTaskAdapterTests(unittest.TestCase):
    def test_gymnasium_lag_wrapper_protocol(self):
        from gym_adapter import GymnasiumLagWrapper

        env = GymnasiumLagWrapper(_MockGym3ActionEnv(), seed=7, lag=2, cap=25)
        self.assertEqual(env.action_space, (0, 1, 2))
        self.assertEqual(env.obs().shape, (3,))
        self.assertEqual(len(env.pending()), 2)
        # Action 2 is queued behind 2 zeros -> first step executes 0 (x=-0.25)
        obs1, dop1, dead1 = env.step(2)
        self.assertEqual(obs1.shape, (3,))
        self.assertEqual(dop1, 1.0)
        self.assertFalse(dead1)
        self.assertAlmostEqual(float(obs1[0]), -0.25, places=5)

    def test_text_corpus_factory_is_one_character_per_frame(self):
        import os
        import tempfile

        from text_corpus_env import make_text_corpus_factory

        text = "abcdefghij" * 40
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "corpus.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            factory = make_text_corpus_factory(
                path, vocab_size=32, ctx_len=4, lag=0, cap=12,
                max_chars=400,
            )
            env = factory(seed=200)
            start = env.pos
            for frame in range(12):
                obs, _dopamine, dead = env.step(0)
                self.assertEqual(env.t, frame + 1)
                self.assertEqual(env.pos, start + frame + 1)
                self.assertEqual(obs.shape, (5,))
            self.assertTrue(dead)
            self.assertTrue(env.dead)

    def test_delayed_mountaincar_3actions_and_lag(self):
        from mountaincar_env import DelayedMountainCar

        env = DelayedMountainCar(seed=11, lag=2, cap=50)
        self.assertEqual(env.action_space, (0, 1, 2))
        self.assertEqual(env.obs().shape, (3,))
        self.assertEqual(len(env.pending()), 2)
        for _ in range(50):
            obs, _dop, dead = env.step(2)
            self.assertEqual(obs.shape, (3,))
            if dead:
                break
        self.assertTrue(env.dead)

    def test_full_phase17_run_seed_on_3action_mountaincar(self):
        from evaluator import run_seed

        row = run_seed(
            dict(
                env="mountaincar",
                seed=100,
                steps=400,
                coverage=0.2,
                cap=60,
                max_nodes=120,
                epochs=1,
                lag=2,
                eval_seeds=[200, 201],
                eval_episodes=1,
                decision="chained",
                chain_adaptive=True,
                chain_chunk_size=2,
                chain_hops=3,
                chain_max_hops=4,
                chain_beam_width=3,
                chain_wide_beam_width=4,
                chain_demand_online_every=2,
                chain_demand_rel_pairs=2,
                chain_demand_min_terminal=4,
                world_online_refit_gain=0.30,
                world_online_min_frames=50,
                world_online_every=1,
                regime_value_weight=0.5,
                regime_n_regimes=6,
                regime_online_every=1,
                regime_online_frames=40,
                regime_failure_weight=0.25,
                regime_abstain_lcb=0.45,
            )
        )
        self.assertEqual(len(row["evals"]), 2)
        self.assertGreater(row["frames"], 0)

    def test_trainer_appends_seed_transitions(self):
        from mountaincar_env import make_mountaincar_factory
        from substrate_generic import collect
        from trainer import fit

        factory = make_mountaincar_factory(lag=2, cap=20)
        demo, _counts = collect(
            100, steps=20, coverage=0.0, lag=2, env_factory=factory,
        )
        for transition in demo:
            transition["episode"] = int(transition["episode"]) + 1000
        _world, agent = fit(
            100, steps=60, coverage=0.1, max_nodes=80, epochs=1, lag=2,
            env_factory=factory, seed_transitions=demo,
        )
        self.assertGreaterEqual(
            len(agent.milestone_training_rows), 60 + len(demo),
        )


    def test_mountaincar_progress_feedback_is_monotone(self):
        from mountaincar_env import DelayedMountainCar

        env = DelayedMountainCar(seed=0, lag=0, cap=20, progress_weight=0.5)
        values = []
        for position in (-1.0, -0.5, 0.0, 0.4):
            env.position = position
            values.append(env.feedback()["dopamine"])
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        self.assertLess(values[2], values[3])
        # Off by default: the sparse baseline is unchanged.
        plain = DelayedMountainCar(seed=0, lag=0, cap=20)
        plain.position = 0.4
        self.assertEqual(plain.feedback()["dopamine"], 0.0)


    def test_collect_keeps_the_acting_action_for_three_actions(self):
        from pendulum_env import make_pendulum_factory
        from substrate_generic import collect

        factory = make_pendulum_factory(lag=1, cap=40)
        rows, _counts = collect(
            100, steps=300, coverage=0.1, lag=1, env_factory=factory,
        )
        history = np.asarray([row["history"] for row in rows], dtype=float)
        self.assertEqual(history.shape[1], 2)
        # The delayed slot must carry the previously issued action.  It was
        # previously left at zero for every non-binary action space, which made
        # the acting action invisible to the world model at lag >= 1.
        self.assertGreater(len(np.unique(history[:, 1])), 1)
        for previous, current in zip(rows, rows[1:]):
            if previous["episode"] == current["episode"]:
                self.assertEqual(
                    float(current["history"][1]),
                    float(previous["history"][0]),
                )
        # The acting action is history[lag]; it must move theta_dot.
        observations = np.asarray([row["obs"] for row in rows], dtype=float)
        next_observations = np.asarray(
            [row["next_obs"] for row in rows], dtype=float,
        )
        delta = next_observations[:, 1] - observations[:, 1]
        correlation = float(np.corrcoef(history[:, 1], delta)[0, 1])
        self.assertGreater(correlation, 0.5)

    def test_run_seed_forwards_the_readout_flags(self):
        from evaluator import run_seed

        row = run_seed(dict(
            env="cartpole",
            seed=100,
            steps=200,
            coverage=0.1,
            cap=60,
            max_nodes=200,
            epochs=1,
            lag=2,
            value_readout="association",
            hazard_readout="calibrated",
            eval_seeds=[200],
            eval_episodes=1,
        ))
        self.assertEqual(row["readouts"]["value"], "association")
        self.assertEqual(row["readouts"]["hazard"], "calibrated")

    def test_run_seed_with_outcome_weight(self):
        from evaluator import run_seed

        task = dict(
            env="memory_visible",
            seed=100,
            steps=300,
            coverage=0.1,
            cap=40,
            max_nodes=300,
            epochs=1,
            lag=0,
            decision="chained",
            chain_chunk_size=2,
            chain_hops=3,
            chain_beam_width=4,
            chain_max_hops=2,
            chain_wide_beam_width=4,
            eval_seeds=[200],
            eval_episodes=1,
        )
        plain = run_seed(dict(task))
        weighted = run_seed(dict(task, outcome_weight=5.0))
        self.assertEqual(len(plain["evals"]), 1)
        self.assertEqual(len(weighted["evals"]), 1)

    def test_run_seed_with_eval_physics(self):
        from evaluator import run_seed

        task = dict(
            env="cartpole",
            seed=100,
            steps=300,
            coverage=0.1,
            cap=100,
            max_nodes=300,
            epochs=1,
            lag=2,
            eval_seeds=[200],
            eval_episodes=1,
        )
        nominal = run_seed(dict(task))
        self.assertEqual(nominal["evals"][0]["physics"], {})
        shifted = run_seed(dict(task, eval_physics={"gravity": 11.0}))
        self.assertEqual(shifted["evals"][0]["physics"], {"gravity": 11.0})


    def test_run_seed_with_stage_chain_value(self):
        from evaluator import run_seed

        row = run_seed(dict(
            env="mountaincar",
            seed=100,
            steps=1000,
            coverage=0.1,
            cap=50,
            max_nodes=300,
            epochs=1,
            lag=2,
            eval_seeds=[200],
            eval_episodes=1,
            decision="chained",
            chain_adaptive=True,
            chain_meta_lcb=0.0,
            chain_chunk_size=2,
            chain_hops=2,
            chain_max_hops=2,
            chain_beam_width=2,
            chain_wide_beam_width=2,
            stage_memory=True,
            stage_tree_value_weight=0.5,
            regime_value_weight=0.0,
        ))
        self.assertEqual(len(row["evals"]), 1)


    def test_run_seed_with_demo_potential(self):
        from evaluator import run_seed
        from mountaincar_env import make_mountaincar_factory
        from substrate_generic import collect

        factory = make_mountaincar_factory(lag=0, cap=40)
        demo, _counts = collect(
            100, steps=100, coverage=0.0, lag=0, env_factory=factory,
        )
        for transition in demo:
            transition["episode"] = int(transition["episode"]) + 1000
        task = dict(
            env="mountaincar",
            seed=100,
            steps=500,
            coverage=0.1,
            cap=40,
            max_nodes=300,
            epochs=1,
            lag=0,
            eval_seeds=[200],
            eval_episodes=1,
            decision="chained",
            chain_adaptive=True,
            chain_meta_lcb=0.0,
            chain_chunk_size=2,
            chain_hops=2,
            chain_max_hops=2,
            chain_beam_width=2,
            chain_wide_beam_width=2,
            seed_transitions=demo,
            demo_potential_weight=0.2,
            demo_potential_gamma=0.9,
        )
        self.assertEqual(len(run_seed(dict(task))["evals"]), 1)
        # Observation-only mode: the demo trains the potential, not the world
        # model; the dynamics come from the normal stream.
        self.assertEqual(
            len(run_seed(dict(task, demo_potential_only=True))["evals"]), 1,
        )


if __name__ == "__main__":
    unittest.main()
