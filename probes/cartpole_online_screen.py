"""Long-online CartPole screen (phase-12 style, with online adaptation).

The short screen in ``cartpole_physics_screen.py`` fits a model and evaluates a
handful of worlds.  The archived CartPole result was produced by a *long online*
run: many episodes per seed with the regime continuation, controllable feature
demand and world-variable nodes updating during evaluation.  This probe runs
that protocol and reports the per-episode trajectory so the climb (or the
absence of one) is visible.

Usage:
    python probes/cartpole_online_screen.py --seeds 100 --episodes 60 \
        --cap 500 --variants nominal gravity_x1.25
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402

BASE_GRAVITY = 9.8
BASE_MASSPOLE = 0.1

VARIANTS = (
    ("nominal", {}),
    ("gravity_x1.12", {"gravity": BASE_GRAVITY * 1.12}),
    ("gravity_x1.25", {"gravity": BASE_GRAVITY * 1.25}),
    ("gravity_x0.75", {"gravity": BASE_GRAVITY * 0.75}),
    ("masspole_x1.5", {"masspole": BASE_MASSPOLE * 1.5}),
)


def _summary(frames, warmup, cap):
    values = np.asarray(frames, dtype=float)
    after = values[int(warmup):] if len(values) > int(warmup) else values
    return dict(
        mean=float(values.mean()),
        median=float(np.median(values)),
        max=float(values.max()),
        capped=int(np.sum(values >= cap)),
        after_warmup_mean=float(after.mean()),
        after_warmup_median=float(np.median(after)),
        last10_mean=float(values[-10:].mean()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=200)
    parser.add_argument("--variants", nargs="+", default=None)
    # Phase-12 online stack.
    parser.add_argument("--regime-weight", type=float, default=1.0)
    parser.add_argument("--regime-online-every", type=int, default=2)
    parser.add_argument("--regime-n-regimes", type=int, default=16)
    parser.add_argument("--regime-min-dwell", type=int, default=6)
    parser.add_argument("--regime-k-stages", type=int, default=8)
    parser.add_argument("--regime-abstain-lcb", type=float, default=0.45)
    parser.add_argument("--demand-weight", type=float, default=0.10)
    parser.add_argument("--demand-online-every", type=int, default=2)
    parser.add_argument("--demand-ema", type=float, default=0.30)
    parser.add_argument("--demand-min-frames", type=int, default=600)
    parser.add_argument("--demand-min-terminal", type=int, default=1)
    parser.add_argument("--world-variables", action="store_true")
    parser.add_argument("--world-var-abstain-lcb", type=float, default=0.55)
    parser.add_argument("--meta-lcb", type=float, default=0.65)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    variants = [
        (name, physics) for name, physics in VARIANTS
        if args.variants is None or name in args.variants
    ]

    base = dict(
        env="cartpole",
        steps=args.steps,
        epochs=args.epochs,
        max_nodes=args.nodes,
        coverage=args.coverage,
        cap=args.cap,
        lag=args.lag,
        eval_seeds=[args.eval_seed],
        eval_episodes=args.episodes,
        decision="chained",
        chain_adaptive=True,
        chain_chunk_size=2,
        chain_hops=3,
        chain_beam_width=4,
        chain_max_hops=5,
        chain_wide_beam_width=6,
        chain_meta_lcb=args.meta_lcb,
        regime_value_weight=args.regime_weight,
        regime_online_every=args.regime_online_every,
        regime_n_regimes=args.regime_n_regimes,
        regime_min_dwell=args.regime_min_dwell,
        regime_k_stages=args.regime_k_stages,
        regime_abstain_lcb=args.regime_abstain_lcb,
        chain_demand_weight=args.demand_weight,
        chain_demand_online_every=args.demand_online_every,
        chain_demand_ema=args.demand_ema,
        chain_demand_min_frames=args.demand_min_frames,
        chain_demand_min_terminal=args.demand_min_terminal,
        world_variables=args.world_variables,
        world_var_abstain_lcb=args.world_var_abstain_lcb,
    )

    results = []
    for seed in seeds:
        for name, physics in variants:
            task = dict(base, seed=seed)
            if physics:
                task["eval_physics"] = dict(physics)
            started = time.time()
            row = run_seed(dict(task))
            frames = [int(item["frames"]) for item in row["evals"]]
            summary = _summary(frames, args.warmup, args.cap)
            results.append(dict(
                seed=int(seed),
                variant=name,
                physics=dict(physics),
                frames=frames,
                elapsed_s=round(time.time() - started, 1),
                **summary,
            ))
            print(
                "seed=%d %-15s mean=%6.1f med=%6.1f max=%5d capped=%3d "
                "after_warmup=%6.1f last10=%6.1f (%.0fs)"
                % (
                    seed, name, summary["mean"], summary["median"],
                    int(summary["max"]), summary["capped"],
                    summary["after_warmup_mean"],
                    summary["last10_mean"], results[-1]["elapsed_s"],
                ),
                flush=True,
            )

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(
            config=dict(
                seeds=seeds, episodes=args.episodes, warmup=args.warmup,
                steps=args.steps, epochs=args.epochs, max_nodes=args.nodes,
                cap=args.cap, lag=args.lag,
                regime_weight=args.regime_weight,
                regime_online_every=args.regime_online_every,
                regime_n_regimes=args.regime_n_regimes,
                regime_min_dwell=args.regime_min_dwell,
                regime_k_stages=args.regime_k_stages,
                regime_abstain_lcb=args.regime_abstain_lcb,
                demand_weight=args.demand_weight,
                demand_online_every=args.demand_online_every,
                demand_min_frames=args.demand_min_frames,
                demand_min_terminal=args.demand_min_terminal,
                world_variables=args.world_variables,
                world_var_abstain_lcb=args.world_var_abstain_lcb,
                meta_lcb=args.meta_lcb,
            ),
            results=results,
        ), indent=2), encoding="utf-8")
        print("report -> %s" % path)


if __name__ == "__main__":
    main()
