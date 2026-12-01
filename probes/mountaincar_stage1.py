"""Stage 1 for MountainCar: seed training with goal-reaching transitions.

The controller that produces the seed is a diagnostic adapter, not part of the
learner.  It proves whether the unchanged world/value/planner can use a small
amount of positive goal signal once that signal exists in the training stream.

Conditions:
    no demo x frames   (current baseline)
    no demo x return   (utility selector, still no goal data)
    demo    x frames   (goal data, survival selector)
    demo    x return   (goal data, utility selector)

Usage:
    python probes/mountaincar_stage1.py --seed 100 --demo-steps 1000 \
        --horizon 20 --episodes 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402
from mountaincar_env import make_mountaincar_factory  # noqa: E402
from substrate_generic import collect  # noqa: E402


def pump_from_obs(obs):
    """Energy pumping from the raw observation [position, velocity, alive]."""
    position = float(obs[0])
    velocity = float(obs[1])
    if velocity > 0.0:
        return 2
    if velocity < 0.0:
        return 0
    return 0 if position < 0.0 else 2


def build_demo(seed, steps, lag, cap, offset=1_000_000, progress_weight=0.0):
    rows, _counts = collect(
        seed, steps=steps, coverage=0.0, lag=lag,
        guide=pump_from_obs, budget=steps,
        env_factory=make_mountaincar_factory(
            lag=lag, cap=cap, progress_weight=progress_weight,
        ),
    )
    for row in rows:
        row["episode"] = int(row["episode"]) + int(offset)
    goals = sum(1 for row in rows if float(row["signals"][0]) >= 10.0)
    return rows, goals


def summarize(label, result):
    rows = result["evals"]
    frames = [int(row["frames"]) for row in rows]
    passes = [int(row["passes"]) for row in rows]
    returns = [float(row.get("episode_return", 0.0)) for row in rows]
    portfolio = result.get("portfolio") or {}
    summary = portfolio.get("summary") or {}
    blocks = summary.get("blocks") or []
    arms = summary.get("arms") or {}
    print(
        "%-12s goals=%2d/%2d frames=%6.1f return=%8.2f blocks=%s"
        % (
            label,
            sum(1 for value in passes if value > 0),
            len(passes),
            sum(frames) / max(1, len(frames)),
            sum(returns) / max(1, len(returns)),
            [
                (block["arm"], block.get("mean_reward"), block["win"])
                for block in blocks
            ],
        )
    )
    if arms:
        print("             arms=%s" % {
            name: (arm.get("survival_mean"), arm.get("survival_n"))
            for name, arm in arms.items()
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--demo-steps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--demo-seed", type=int, default=100)
    parser.add_argument("--feature-value-weight", type=float, default=0.02)
    parser.add_argument("--value-trust-samples", type=float, default=150.0)
    parser.add_argument("--chain-chunk-size", type=int, default=2)
    parser.add_argument("--chain-hops", type=int, default=3)
    parser.add_argument("--chain-max-hops", type=int, default=5)
    parser.add_argument("--progress-weight", type=float, default=0.0)
    parser.add_argument("--conditions", choices=("all", "demo", "control"),
                        default="all")
    args = parser.parse_args()

    demo, demo_goals = build_demo(
        args.demo_seed, args.demo_steps, args.lag, args.cap,
        progress_weight=args.progress_weight,
    )
    print("demo: rows=%d goal_transitions=%d" % (len(demo), demo_goals))

    base = dict(
        env="mountaincar",
        mountaincar_progress=args.progress_weight,
        seed=args.seed,
        steps=args.steps,
        coverage=args.coverage,
        max_nodes=5000,
        birth_threshold=0.45,
        epochs=5,
        cap=args.cap,
        horizon=args.horizon,
        lag=args.lag,
        eval_seeds=list(range(200, 200 + args.episodes)),
        eval_episodes=1,
        decision="chained",
        chain_chunk_size=args.chain_chunk_size,
        chain_hops=args.chain_hops,
        chain_beam_width=4,
        chain_max_hops=args.chain_max_hops,
        chain_wide_beam_width=6,
        chain_portfolio=True,
        portfolio_exploration=2.0,
        portfolio_feedback=3.0,
        portfolio_rollout=16,
        portfolio_block=10,
        feature_value_weight=args.feature_value_weight,
        value_trust_samples=args.value_trust_samples,
        regime_value_weight=0.10,
        regime_online_every=2,
        regime_abstain_lcb=0.45,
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

    if args.conditions in ("all", "control"):
        for reward in ("frames", "return"):
            summarize(
                "no-demo/%s" % reward,
                run_seed(dict(base, portfolio_reward=reward)),
            )
    if args.conditions in ("all", "demo"):
        for reward in ("frames", "return"):
            summarize(
                "demo/%s" % reward,
                run_seed(dict(
                    base, portfolio_reward=reward, seed_transitions=demo,
                )),
            )


if __name__ == "__main__":
    main()
