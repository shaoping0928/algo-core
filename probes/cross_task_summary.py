"""Summarise cross-task runs with the metric that actually scores each task.

The CLI can already run the same stack on Flappy, CartPole, MountainCar and the
symbolic-sequence task.  ``frames`` is the survival score only for the first
two; MountainCar scores goal reaches (``passes``) and the sequence task scores
matches (``passes``).  This probe is diagnostic: it selects a task label only
to choose the reported column, it never feeds the label back to the learner.

Config labels are inferred from the report filename (the part before ``_s<seed>``
after stripping a leading ``x<task>_``).  Use ``--config`` to override.

Usage:
    python probes/cross_task_summary.py --task mountaincar \
        --reports results/xmc_*.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# task -> (primary metric, description)
TASK_METRICS = {
    "flappy": ("frames", "survival frames"),
    "cartpole": ("frames", "balance frames"),
    "pendulum": ("frames", "upright frames"),
    "memory": ("passes", "matched cues"),
    "mountaincar": ("passes", "goal reaches"),
    "seq": ("passes", "matched tokens"),
    "text": ("passes", "matched characters"),
}


def _load(path, cap=0.0):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    seed = int(rows[0]["train_seed"])
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    passes = np.asarray([row.get("passes", 0) for row in rows], dtype=float)
    returns = np.asarray(
        [
            row.get("episode_return", row.get("return", 0.0))
            for row in rows
        ],
        dtype=float,
    )
    return seed, dict(
        n=len(rows),
        frames=float(frames.mean()),
        frames_median=float(np.median(frames)),
        capped=int(np.sum(frames >= cap)) if cap > 0.0 else 0,
        passes=float(passes.mean()),
        passes_total=float(passes.sum()),
        returns=float(returns.mean()),
    )


def _label(path, task, override):
    if override:
        return override
    stem = Path(path).stem
    # Report names are written as ``x<task>_<config>_s<seed>.json``; drop the
    # leading task tag rather than hard-coding every task spelling.
    parts = stem.split("_")
    if len(parts) > 1 and parts[0].startswith("x"):
        parts = parts[1:]
    stem = "_".join(parts)
    return stem.rsplit("_s", 1)[0]


def _reference(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    grouped = defaultdict(list)
    for row in data["rows"]:
        grouped[int(row["train_seed"])].append(float(row["frames"]))
    return {seed: float(np.mean(values)) for seed, values in grouped.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASK_METRICS))
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--reference", default="")
    parser.add_argument("--config", default="",
                        help="override the config label inferred from filenames")
    parser.add_argument("--cap", type=float, default=0.0,
                        help="episode cap; counts capped frames when positive")
    args = parser.parse_args()

    primary, label = TASK_METRICS[args.task]
    ref = _reference(args.reference) if args.reference else {}
    grouped = defaultdict(list)
    for path in args.reports:
        seed, stats = _load(path, cap=args.cap)
        grouped[_label(path, args.task, args.config)].append((seed, stats))

    print("task=%s primary=%s (%s)" % (args.task, primary, label))
    print("config | seed | n | frames | median | capped | %s | total | return" % primary)
    means = {}
    for config in sorted(grouped):
        rows = sorted(grouped[config], key=lambda item: item[0])
        values = []
        for seed, stats in rows:
            score = stats[primary]
            values.append(score)
            print(
                " %-9s | %4d | %3d | %7.1f | %6.1f | %6d | %8.2f | %7.1f | %7.2f"
                % (
                    config,
                    seed,
                    stats["n"],
                    stats["frames"],
                    stats["frames_median"],
                    stats["capped"],
                    score,
                    stats["passes_total"] if primary == "passes" else 0.0,
                    stats["returns"],
                )
            )
        means[config] = float(np.mean(values))

    print("\naggregate %s" % primary)
    for config in sorted(means):
        print("  %-9s %.2f" % (config, means[config]))

    if ref:
        print("\nvs reference frames (per seed)")
        for config in sorted(grouped):
            deltas = [
                (seed, stats[primary] - ref[seed])
                for seed, stats in sorted(grouped[config], key=lambda item: item[0])
                if seed in ref
            ]
            if not deltas:
                continue
            positive = sum(1 for _, delta in deltas if delta > 0)
            print("  %-9s %d/%d positive | %s" % (
                config, positive, len(deltas),
                ", ".join("%d:%+.0f" % pair for pair in deltas)))


if __name__ == "__main__":
    main()
