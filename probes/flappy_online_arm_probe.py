"""Paired static-vs-online arms on a single trained Flappy model.

``run_seed`` normally trains inside each evaluation task, so comparing an
online arm against a static control would retrain the model once per arm.  The
online machinery only runs at evaluation time, so this probe trains once,
monkeypatches ``evaluator.fit`` to hand out deep copies of that model, and then
runs several evaluation arms against exactly the same weights.

Arms differ only in the evaluation-side online switches:

* static: regime value + adaptive search, no online updates
* online: regime online, world refit, and demand online

Every arm is scored on the same held-out worlds and pipe spacings.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402  (sets the repository import paths)
import evaluator  # noqa: E402


def _task(seed, spacing, online, eval_seeds, base):
    task = dict(
        seed=int(seed),
        env="flappy",
        steps=int(base["steps"]),
        coverage=float(base["coverage"]),
        cap=int(base["cap"]),
        max_nodes=int(base["max_nodes"]),
        horizon=int(base["horizon"]),
        epochs=int(base["epochs"]),
        step_stride=2,
        decision="chained",
        eval_seeds=[int(s) for s in eval_seeds],
        eval_episodes=1,
        eval_spacing=float(spacing),
        chain_chunk_size=2,
        chain_hops=2,
        chain_beam_width=2,
        chain_adaptive=True,
        chain_max_hops=3,
        chain_wide_beam_width=3,
        regime_value_weight=0.10,
    )
    if online:
        task.update(
            regime_online_every=2,
            regime_abstain_lcb=0.45,
            world_online_refit_gain=0.30,
            world_online_min_frames=300,
            world_online_every=2,
            world_online_min_clean_rows=int(base["min_clean_rows"]),
            world_online_z=float(base["refit_z"]),
            chain_demand_online_every=2,
            chain_demand_min_frames=300,
            chain_demand_rel_pairs=2,
            chain_demand_min_terminal=0,
        )
    else:
        task.update(
            regime_online_every=0,
            world_online_refit_gain=0.0,
            chain_demand_online_every=0,
        )
    return task


def _summarise(result):
    evals = result.get("evals") or []
    frames = [int(row["frames"]) for row in evals]
    passes = [int(row["passes"]) for row in evals]
    total_frames = int(sum(frames))
    total_passes = int(sum(passes))
    refit = result.get("world_refit")
    regime = (result.get("regime_continuation") or {}).get("online")
    return dict(
        frames=frames,
        passes=passes,
        mean_frames=float(np.mean(frames)) if frames else 0.0,
        median_frames=float(np.median(frames)) if frames else 0.0,
        total_passes=total_passes,
        passes_per_1k=(
            round(1000.0 * total_passes / total_frames, 2)
            if total_frames else None
        ),
        frames_per_pass=(
            round(total_frames / total_passes, 1) if total_passes else None
        ),
        refitted=(None if refit is None else bool(refit.get("refitted"))),
        refit_rel_gain=(None if refit is None else refit.get("last_rel_gain")),
        refit_episodes=(None if refit is None else refit.get("episodes_seen")),
        regime_updates=(None if not regime else int(regime.get("updates", 0))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--eval-seeds", type=int, nargs="+",
                        default=[120, 121, 122, 123, 124])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=2000)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--cap", type=int, default=900)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--spacings", type=float, nargs="+", default=[0.8, 1.2])
    parser.add_argument("--min-clean-rows", type=int, default=500)
    parser.add_argument("--refit-z", type=float, default=1.64)
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    base = dict(
        steps=args.steps, epochs=args.epochs, max_nodes=args.max_nodes,
        coverage=args.coverage, cap=args.cap, horizon=args.horizon,
        min_clean_rows=args.min_clean_rows, refit_z=args.refit_z,
    )
    world, agent = evaluator.fit(
        args.seed, steps=args.steps, coverage=args.coverage,
        epochs=args.epochs, max_nodes=args.max_nodes,
    )
    base_world = copy.deepcopy(world)
    base_agent = copy.deepcopy(agent)

    def cached_fit(seed, **kwargs):  # noqa: ARG001  (matches trainer.fit)
        return copy.deepcopy(base_world), copy.deepcopy(base_agent)

    evaluator.fit = cached_fit

    rows = []
    for online in (False, True):
        arm = "online" if online else "static"
        for spacing in args.spacings:
            result = evaluator.run_seed(
                _task(args.seed, spacing, online, args.eval_seeds, base)
            )
            row = _summarise(result)
            row.update(arm=arm, spacing=float(spacing))
            rows.append(row)
            print(
                "  %-6s spacing %.2f frames %s passes %s "
                "pass/1k %s refit %s regime %s"
                % (
                    arm, spacing, row["frames"], row["passes"],
                    row["passes_per_1k"], row["refitted"], row["regime_updates"],
                )
            )
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(dict(seed=args.seed, config=vars(args), rows=rows),
                      handle, indent=2, sort_keys=True)
        print("report written to %s" % args.report)


if __name__ == "__main__":
    main()
