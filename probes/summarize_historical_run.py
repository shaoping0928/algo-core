"""Summarise a historical Flappy evaluation report.

The historical protocol scores six training seeds on evaluation worlds
``200-299`` (600 episodes) and re-aggregates the never-touched subset
``260-299`` (240 episodes).  This script prints both slices plus the per-seed
breakdown and the online world-refit census, so a reproduction can be compared
with the recorded Phase 16/17 numbers.
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def _slice(rows, cap):
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    passes = np.asarray([row["passes"] for row in rows], dtype=float)
    return dict(
        n=len(rows),
        mean=round(float(frames.mean()), 1) if len(rows) else 0.0,
        median=round(float(np.median(frames)), 1) if len(rows) else 0.0,
        p90=round(float(np.quantile(frames, 0.90)), 1) if len(rows) else 0.0,
        max=round(float(frames.max()), 1) if len(rows) else 0.0,
        passes=int(passes.sum()),
        capped=int(np.sum(frames >= cap)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--holdout-min", type=int, default=260)
    parser.add_argument("--cap", type=float, default=5000.0)
    args = parser.parse_args()

    with open(args.report, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]

    print("all episodes:", _slice(rows, args.cap))
    holdout = [row for row in rows if int(row["eval_seed"]) >= args.holdout_min]
    print("held-out >= %d:" % args.holdout_min, _slice(holdout, args.cap))

    per_seed = defaultdict(list)
    for row in rows:
        per_seed[int(row["train_seed"])].append(row)
    print("\ntrain_seed  episodes  mean  median  passes")
    for seed in sorted(per_seed):
        stats = _slice(per_seed[seed], args.cap)
        print(" %8d  %8d  %5.1f  %6.1f  %6d"
              % (seed, stats["n"], stats["mean"], stats["median"],
                 stats["passes"]))

    refit = data.get("world_refit") or []
    if refit:
        print("\nworld refit census")
        for item in refit:
            census = item.get("census") or {}
            print(
                " seed %d: refitted=%s episodes=%s frames=%s clean=%s "
                "rel_gain=%s se=%s"
                % (
                    item.get("seed"),
                    census.get("refitted"),
                    census.get("episodes_seen"),
                    census.get("online_frames"),
                    census.get("last_clean_rows"),
                    census.get("last_rel_gain"),
                    census.get("last_se_rel_gain"),
                )
            )


if __name__ == "__main__":
    main()
