"""Flappy adaptation probe for the current base.

Train once on a training world, then evaluate the same agent on held-out worlds
and on stretched pipe spacings.  The spacing shift is the time-scale adaptation
test: training worlds are unaffected, while evaluation stretches the same task
over more frames.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402  (sets the repository import paths)
from evaluator import _curiosity_off, evaluate  # noqa: E402
from trainer import fit  # noqa: E402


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
    parser.add_argument("--decisions", nargs="+",
                        default=["search", "chained"])
    parser.add_argument("--spacings", type=float, nargs="+",
                        default=[0.8, 1.2])
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    world, agent = fit(
        args.seed, steps=int(args.steps), coverage=float(args.coverage),
        epochs=int(args.epochs), max_nodes=int(args.max_nodes),
    )
    rows = []
    for decision in args.decisions:
        for spacing in args.spacings:
            frames = []
            passes = []
            for eval_seed in args.eval_seeds:
                metrics = {}
                with _curiosity_off(agent):
                    length, _actions, _rows = evaluate(
                        args.seed, world, agent, cap=int(args.cap),
                        horizon=int(args.horizon), step_stride=2,
                        env_seed=int(eval_seed) * 10000, episode=0,
                        decision=decision, spacing=float(spacing),
                        chain_chunk_size=2, chain_hops=2,
                        chain_beam_width=2, chain_max_hops=2,
                        chain_wide_beam_width=3,
                        metrics_out=metrics,
                    )
                frames.append(int(length))
                passes.append(int(metrics.get("passes", 0)))
            rows.append(dict(
                decision=decision,
                spacing=float(spacing),
                frames=frames,
                mean_frames=float(np.mean(frames)) if frames else 0.0,
                median_frames=float(np.median(frames)) if frames else 0.0,
                passes=passes,
                total_passes=int(sum(passes)),
                frames_per_pass=(
                    float(np.sum(frames)) / float(sum(passes))
                    if sum(passes) else None
                ),
            ))
            print("  %s spacing %.2f: %s" % (decision, spacing, rows[-1]))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(dict(
                seed=int(args.seed),
                config=vars(args),
                rows=rows,
            ), handle, indent=2, sort_keys=True)
        print("report written to %s" % args.report)


if __name__ == "__main__":
    main()
