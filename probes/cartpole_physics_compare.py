"""Summarise one or more CartPole physics-screen reports.

Reads the JSON reports written by ``probes/cartpole_physics_screen.py`` and
prints a paired table: each configuration's per-seed mean survival frames on
every physics variant, plus its paired change relative to that configuration's
nominal run on the same seed.

Usage:
    python probes/cartpole_physics_compare.py results/cartpole_physics_*.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _load(paths):
    rows = []
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in data["results"]:
            item["source"] = Path(path).name
            rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args()
    rows = _load(args.reports)
    if not rows:
        print("no rows")
        return

    # (regime, world_variables) -> seed -> variant -> mean
    table = {}
    for item in rows:
        config = (float(item["regime_value"]), int(item["world_variables"]))
        table.setdefault(config, {}).setdefault(int(item["seed"]), {})[
            item["variant"]
        ] = float(item["frames_mean"])

    variants = sorted({
        variant for per_seed in table.values()
        for cell in per_seed.values() for variant in cell
    })

    for config in sorted(table):
        regime, world_variables = config
        print("")
        print("regime=%.2f world_variables=%d" % (regime, world_variables))
        header = "%-18s" % "variant"
        seeds = sorted(table[config])
        for seed in seeds:
            header += " %10s" % ("s%d" % seed)
        header += " %10s" % "mean"
        print(header)
        nominal = {
            seed: table[config][seed].get("nominal") for seed in seeds
        }
        for variant in variants:
            line = "%-18s" % variant
            values = []
            for seed in seeds:
                value = table[config][seed].get(variant)
                values.append(value)
                line += " %10s" % ("-" if value is None else "%.1f" % value)
            finite = [value for value in values if value is not None]
            line += " %10s" % ("-" if not finite else "%.1f" % np.mean(finite))
            print(line)
        print("")
        print("%-18s" % "paired vs nominal")
        for variant in variants:
            if variant == "nominal":
                continue
            line = "%-18s" % variant
            deltas = []
            for seed in seeds:
                value = table[config][seed].get(variant)
                base = nominal.get(seed)
                delta = None if value is None or base is None else value - base
                deltas.append(delta)
                line += " %10s" % ("-" if delta is None else "%+.1f" % delta)
            finite = [value for value in deltas if value is not None]
            line += " %10s" % ("-" if not finite else "%+.1f" % np.mean(finite))
            print(line)

        # Per-world paired test when raw frames are available: the same eval
        # seeds are used for every variant, so world i is directly comparable.
        raw = {}
        for item in rows:
            key = (float(item["regime_value"]), int(item["world_variables"]))
            if key != config or "frames" not in item:
                continue
            raw[(int(item["seed"]), item["variant"])] = np.asarray(
                item["frames"], dtype=float,
            )
        if raw and ("nominal" in variants):
            print("")
            print("%-18s %10s %10s %10s %10s" % (
                "world-paired", "mean", "se", "worse%", "n",
            ))
            for variant in variants:
                if variant == "nominal":
                    continue
                pooled = []
                for seed in seeds:
                    a = raw.get((seed, variant))
                    b = raw.get((seed, "nominal"))
                    if a is None or b is None or len(a) != len(b):
                        continue
                    pooled.append(a - b)
                if not pooled:
                    continue
                deltas = np.concatenate(pooled)
                se = deltas.std(ddof=1) / np.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
                print("%-18s %10.1f %10.1f %9.1f%% %10d" % (
                    variant, deltas.mean(), se,
                    100.0 * float(np.mean(deltas < 0.0)), len(deltas),
                ))


if __name__ == "__main__":
    main()
