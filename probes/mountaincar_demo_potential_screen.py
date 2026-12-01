"""Three-seed screen for the demonstration return-to-go potential."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from demo_potential import DemoPotential  # noqa: E402
from evaluator import evaluate  # noqa: E402
from mountaincar_env import make_mountaincar_factory  # noqa: E402
from mountaincar_stage1 import build_demo  # noqa: E402
from trainer import fit  # noqa: E402


def _summarize(weight, frames, actions, transitions):
    positions = [float(row["obs"][0]) for row in transitions]
    goals = sum(
        1 for row in transitions if float(row["signals"][0]) >= 10.0
    )
    actions = np.asarray(actions, dtype=int)
    return dict(
        weight=weight,
        goals=goals,
        frames=frames,
        low=min(positions) if positions else 0.0,
        high=max(positions) if positions else 0.0,
        left=int(np.sum(actions == 0)),
        coast=int(np.sum(actions == 1)),
        right=int(np.sum(actions == 2)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--weights", nargs="+", type=float,
                        default=[0.0, 0.2])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--demo-steps", type=int, default=2000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--potential-only", action="store_true",
                        help="fit the world model without the demo actions")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    for seed in seeds:
        demo, demo_goals = build_demo(
            seed, args.demo_steps, args.lag, args.cap,
        )
        potential = DemoPotential.fit_rows(demo, gamma=args.gamma, k=5)
        factory = make_mountaincar_factory(lag=args.lag, cap=args.cap)
        world, agent = fit(
            seed, steps=args.steps, coverage=0.1, max_nodes=5000,
            epochs=5, lag=args.lag, env_factory=factory,
            seed_transitions=None if args.potential_only else demo,
        )
        for weight in args.weights:
            total_goals = 0
            total_frames = 0
            actions = []
            transitions = []
            for offset in range(args.episodes):
                frames, episode_actions, episode_rows = evaluate(
                    seed, world, agent, cap=args.cap, horizon=20,
                    lag=args.lag,
                    decision="chained", chain_chunk_size=2, chain_hops=5,
                    chain_beam_width=6, chain_max_hops=5,
                    chain_wide_beam_width=6,
                    stage_value=potential.penalty,
                    stage_value_weight=weight,
                    env_factory=factory, env_seed=200 + offset, record=True,
                )
                total_goals += sum(
                    1 for row in episode_rows
                    if float(row["signals"][0]) >= 10.0
                )
                total_frames += frames
                actions.extend(episode_actions)
                transitions.extend(episode_rows)
            summary = _summarize(
                weight, total_frames, actions, transitions,
            )
            print(
                "seed=%d weight=%.2f demo_goals=%d goals=%d/%d "
                "frames=%.1f pos=[%+.2f,%+.2f] actions=%d/%d/%d"
                % (
                    seed, weight, demo_goals, total_goals, args.episodes,
                    summary["frames"] / max(1, args.episodes),
                    summary["low"], summary["high"],
                    summary["left"], summary["coast"], summary["right"],
                )
            )


if __name__ == "__main__":
    main()
