"""Compare the predictive-tree stage value against the no-value baseline.

The tree is built from 20k MountainCar rows and its root feedback becomes a
stage penalty.  The question is whether that long-range prior changes a shallow
chained planner (2-frame chunks x 5 hops = 10 frames) when the low-level search
alone cannot see the goal.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402


def summarize(label, result):
    rows = result["evals"]
    frames = [int(row["frames"]) for row in rows]
    passes = [int(row["passes"]) for row in rows]
    returns = [float(row.get("episode_return", 0.0)) for row in rows]
    print(
        "%-12s goals=%2d/%2d frames=%6.1f return=%8.2f"
        % (
            label,
            sum(1 for value in passes if value > 0),
            len(passes),
            sum(frames) / max(1, len(frames)),
            sum(returns) / max(1, len(returns)),
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--hops", type=int, default=5)
    parser.add_argument("--weights", nargs="+", type=float, default=[0.0, 0.5])
    args = parser.parse_args()

    base = dict(
        env="mountaincar",
        seed=args.seed,
        steps=args.steps,
        coverage=0.1,
        max_nodes=5000,
        epochs=5,
        cap=args.cap,
        horizon=20,
        lag=args.lag,
        eval_seeds=list(range(200, 200 + args.episodes)),
        eval_episodes=1,
        decision="chained",
        chain_chunk_size=args.chunk_size,
        chain_hops=args.hops,
        chain_max_hops=args.hops,
        chain_beam_width=4,
        chain_wide_beam_width=6,
        chain_adaptive=True,
        chain_meta_lcb=0.0,
        stage_memory=True,
        regime_value_weight=0.0,
        chain_demand_online_every=4,
        chain_demand_ema=0.30,
        chain_demand_online_frames=12000,
        chain_demand_min_frames=600,
        chain_demand_rel_pairs=2,
        chain_demand_min_terminal=12,
        world_online_refit_gain=0.30,
        world_online_min_frames=1500,
        world_online_every=5,
        world_online_min_clean_rows=0,
        world_online_z=0.0,
    )
    for weight in args.weights:
        summarize(
            "tree=%.2f" % weight,
            run_seed(dict(base, stage_tree_value_weight=weight)),
        )


if __name__ == "__main__":
    main()
