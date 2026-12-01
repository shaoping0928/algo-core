"""Compare long-online CartPole reports.

Reads the JSON reports written by ``probes/cartpole_online_screen.py`` and
prints, per seed, the mean / median / capped count of each physics variant and
the paired change against the nominal run of the same seed.  Episode i is the
same evaluation world for every variant, so the per-episode difference is also
reported with its standard error.

Usage:
    python probes/cartpole_online_compare.py results/cartpole_online_*.json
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
        cap = int(data["config"]["cap"])
        for item in data["results"]:
            item["cap"] = cap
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

    table = {}
    for item in rows:
        table.setdefault(int(item["seed"]), {})[item["variant"]] = item
    variants = sorted({
        variant for per_seed in table.values() for variant in per_seed
    })
    seeds = sorted(table)

    print("%-16s %6s %8s %8s %7s %8s %8s" % (
        "variant", "seed", "mean", "median", "capped", "warmup", "last10",
    ))
    for variant in variants:
        for seed in seeds:
            item = table[seed].get(variant)
            if item is None:
                continue
            print("%-16s %6d %8.1f %8.1f %7d %8.1f %8.1f" % (
                variant, seed, item["mean"], item["median"],
                item["capped"], item["after_warmup_mean"],
                item["last10_mean"],
            ))

    print("")
    print("%-16s %6s %10s %10s %10s" % (
        "paired", "seed", "delta", "se", "worse%",
    ))
    for variant in variants:
        if variant == "nominal":
            continue
        for seed in seeds:
            item = table[seed].get(variant)
            base = table[seed].get("nominal")
            if item is None or base is None:
                continue
            a = np.asarray(item["frames"], dtype=float)
            b = np.asarray(base["frames"], dtype=float)
            n = min(len(a), len(b))
            d = a[:n] - b[:n]
            se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            print("%-16s %6d %+10.1f %10.1f %9.1f%%" % (
                variant, seed, a.mean() - b.mean(), se,
                100.0 * float(np.mean(d < 0.0)),
            ))

    print("")
    print("%-16s %10s %10s %10s" % ("seed-mean", "delta", "worse-seeds", "se"))
    for variant in variants:
        if variant == "nominal":
            continue
        deltas = []
        for seed in seeds:
            item = table[seed].get(variant)
            base = table[seed].get("nominal")
            if item is None or base is None:
                continue
            deltas.append(item["mean"] - base["mean"])
        if not deltas:
            continue
        values = np.asarray(deltas, dtype=float)
        se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        print("%-16s %+10.1f %7d/%d %10.1f" % (
            variant, values.mean(),
            int(np.sum(values < 0.0)), len(values), se,
        ))


if __name__ == "__main__":
    main()
