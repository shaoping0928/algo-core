"""CartPole variable-physics screen.

Trains the same decision stack on the nominal ``DelayedCartPole`` adapter and
scores every trained model on shifted worlds (gravity, pole mass) without
retraining the learner.  The shift lives in the task adapter only; the learner
never sees the physical constants.

Usage:
    python probes/cartpole_physics_screen.py --seeds 100,101,103 \
        --worlds 10 --regime-values 0.65 0.0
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
    ("masspole_x1.5", {"masspole": BASE_MASSPOLE * 1.5}),
    ("both_x1.12_1.5", {"gravity": BASE_GRAVITY * 1.12,
                        "masspole": BASE_MASSPOLE * 1.5}),
)


def _variant_name(physics):
    for name, values in VARIANTS:
        if values == physics:
            return name
    return "custom"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--regime-values", nargs="+", type=float,
                        default=[0.65, 0.0])
    parser.add_argument("--world-variables", action="store_true",
                        help="enable the dynamics-class world variable node")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="subset of variant names to score")
    parser.add_argument("--json", default="", help="write a JSON report")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    variants = [
        (name, physics) for name, physics in VARIANTS
        if args.variants is None or name in args.variants
    ]
    eval_seeds = list(range(200, 200 + int(args.worlds)))

    results = []
    for regime_value in args.regime_values:
        config = dict(
            env="cartpole",
            steps=args.steps,
            epochs=args.epochs,
            max_nodes=args.nodes,
            cap=args.cap,
            lag=args.lag,
            coverage=args.coverage,
            eval_seeds=eval_seeds,
            eval_episodes=1,
            regime_value_weight=regime_value,
            world_variables=args.world_variables,
        )
        for seed in seeds:
            task = dict(config, seed=seed)
            for name, physics in variants:
                started = time.time()
                if physics:
                    task["eval_physics"] = dict(physics)
                else:
                    task.pop("eval_physics", None)
                row = run_seed(dict(task))
                frames = np.asarray(
                    [item["frames"] for item in row["evals"]], dtype=float,
                )
                results.append(dict(
                    regime_value=float(regime_value),
                    world_variables=bool(args.world_variables),
                    seed=int(seed),
                    variant=name,
                    physics=dict(physics),
                    frames=[float(value) for value in frames],
                    frames_mean=float(frames.mean()),
                    frames_std=float(frames.std()),
                    frames_min=float(frames.min()),
                    frames_max=float(frames.max()),
                    worlds=int(len(frames)),
                    elapsed_s=round(time.time() - started, 2),
                ))
                print(
                    "regime=%.2f wv=%d seed=%d %-16s mean=%6.1f "
                    "min=%4.0f max=%4.0f worlds=%d"
                    % (
                        regime_value, int(args.world_variables), seed, name,
                        results[-1]["frames_mean"],
                        results[-1]["frames_min"],
                        results[-1]["frames_max"],
                        results[-1]["worlds"],
                    ),
                    flush=True,
                )

    print("")
    print("%-8s %-4s %-16s %8s %8s" % (
        "regime", "wv", "variant", "mean", "seeds",
    ))
    groups = {}
    for item in results:
        key = (item["regime_value"], item["world_variables"],
               item["variant"])
        groups.setdefault(key, []).append(item["frames_mean"])
    for key in sorted(groups):
        values = np.asarray(groups[key], dtype=float)
        print("%-8.2f %-4d %-16s %8.1f %8s" % (
            key[0], key[1], key[2], values.mean(),
            "/".join("%.0f" % value for value in values),
        ))

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(
            config=dict(
                seeds=seeds, worlds=args.worlds, steps=args.steps,
                epochs=args.epochs, max_nodes=args.nodes, cap=args.cap,
                lag=args.lag, coverage=args.coverage,
            ),
            results=results,
        ), indent=2), encoding="utf-8")
        print("report -> %s" % path)


if __name__ == "__main__":
    main()
