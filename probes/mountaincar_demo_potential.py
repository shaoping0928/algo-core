"""Use the demonstration's return-to-go as a potential and ask whether the
planner then chooses the away/return sequence.

The demo labels each state with its discounted future valence.  The potential
is a k-nearest-neighbour read over (position, velocity); no MountainCar force,
goal coordinate or action rule is used.  A successful run should spend more
steps moving away first and then choose the right push, unlike the flat value
readout.
"""
import argparse
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import evaluate  # noqa: E402
from mountaincar_env import make_mountaincar_factory  # noqa: E402
from mountaincar_stage1 import build_demo  # noqa: E402
from trainer import fit  # noqa: E402


class DemoPotential:
    def __init__(self, rows, gamma=0.99, k=5):
        episodes = defaultdict(list)
        for row in rows:
            episodes[row["episode"]].append(row)
        states, values = [], []
        for episode in episodes.values():
            returns = [0.0] * len(episode)
            future = 0.0
            for index in reversed(range(len(episode))):
                signals = np.asarray(episode[index]["signals"], dtype=float)
                future = (
                    float(signals[0]) - float(signals[1])
                    + gamma * future
                )
                returns[index] = future
            for index, row in enumerate(episode):
                states.append(np.asarray(row["obs"], dtype=float)[:2])
                values.append(returns[index])
        self.states = np.asarray(states, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.gamma = float(gamma)
        self.k = int(k)

    def __call__(self, states):
        states = np.asarray(states, dtype=float)[:, :2]
        distances = np.linalg.norm(
            states[:, None, :] - self.states[None, :, :], axis=2,
        )
        indices = np.argsort(distances, axis=1)[:, :self.k]
        nearest = np.take_along_axis(distances, indices, axis=1)
        weights = 1.0 / (nearest + 1e-6)
        values = self.values[indices]
        return (weights * values).sum(axis=1) / weights.sum(axis=1)

    def penalty(self, states, sequences):
        del sequences
        return -self(states)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=200)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--demo-steps", type=int, default=2000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--weights", nargs="+", type=float,
                        default=[0.0, 0.2, 0.5, 1.0])
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()

    demo, goals = build_demo(args.seed, args.demo_steps, 0, args.cap)
    potential = DemoPotential(demo, gamma=args.gamma)
    print(
        "demo rows=%d goals=%d potential states=%d value=[%.2f,%.2f]"
        % (
            len(demo), goals, len(potential.states),
            float(potential.values.min()), float(potential.values.max()),
        )
    )
    factory = make_mountaincar_factory(lag=0, cap=args.cap)
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=0, env_factory=factory, seed_transitions=demo,
    )

    for weight in args.weights:
        total_goals = 0
        total_frames = 0
        total_actions = np.zeros(3, dtype=int)
        all_positions = []
        for offset in range(args.episodes):
            eval_seed = args.eval_seed + offset
            frames, actions, transitions = evaluate(
                args.seed, world, agent, cap=args.cap, horizon=20, lag=0,
                decision="chained", chain_chunk_size=2, chain_hops=5,
                chain_beam_width=6, chain_max_hops=5,
                chain_wide_beam_width=6,
                stage_value=potential.penalty,
                stage_value_weight=weight,
                env_factory=factory, env_seed=eval_seed, record=True,
            )
            positions = [float(row["obs"][0]) for row in transitions]
            total_goals += sum(
                1 for row in transitions
                if float(row["signals"][0]) >= 10.0
            )
            total_frames += frames
            all_positions.extend(positions)
            actions = np.asarray(actions, dtype=int)
            total_actions += np.asarray([
                int(np.sum(actions == 0)),
                int(np.sum(actions == 1)),
                int(np.sum(actions == 2)),
            ])
        print(
            "weight=%.2f goals=%d/%d frames=%5.1f pos=[%+.2f,%+.2f] "
            "actions(0/1/2)=%d/%d/%d"
            % (
                weight, total_goals, args.episodes,
                total_frames / max(1, args.episodes),
                min(all_positions), max(all_positions),
                int(total_actions[0]), int(total_actions[1]),
                int(total_actions[2]),
            )
        )


if __name__ == "__main__":
    main()
