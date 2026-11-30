"""Render a seed x meta-LCB matrix from single-seed reports.

Each cell reports the 100-episode mean and the first sustained adaptive-unlock
episode, so the effect of the unlock threshold can be read across seeds rather
than from one curve.
"""
import argparse
import json

import numpy as np


def _load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    seed = int(rows[0]["train_seed"])
    meta = float((data.get("config") or {}).get("chain_meta_lcb"))
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    events = None
    for item in data.get("online_trace") or []:
        if int(item.get("seed", -1)) == seed:
            events = item.get("events")
            break
    sustained = None
    if events:
        active = [bool(event.get("adaptive_active")) for event in events]
        for index in range(len(active)):
            if all(active[index:]):
                sustained = index + 1
                break
    return seed, meta, dict(
        mean=float(frames.mean()),
        median=float(np.median(frames)),
        capped=int(np.sum(frames >= 5000)),
        sustained=sustained,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    args = parser.parse_args()

    table = {}
    metas = set()
    seeds = set()
    for path in args.reports:
        seed, meta, stats = _load(path)
        table[(seed, meta)] = stats
        seeds.add(seed)
        metas.add(meta)

    metas = sorted(metas)
    seeds = sorted(seeds)
    print("mean frames (sustained unlock episode)")
    header = "seed | " + " | ".join("m=%.2f" % meta for meta in metas)
    print(header)
    for seed in seeds:
        cells = []
        for meta in metas:
            stats = table.get((seed, meta))
            if stats is None:
                cells.append("      -      ")
            else:
                cells.append("%7.1f (%s)" % (stats["mean"], stats["sustained"]))
        print(" %4d | %s" % (seed, " | ".join(cells)))

    print("\nmedian frames")
    print(header)
    for seed in seeds:
        cells = []
        for meta in metas:
            stats = table.get((seed, meta))
            cells.append("      -  " if stats is None else "%7.1f  " % stats["median"])
        print(" %4d | %s" % (seed, " | ".join(cells)))


if __name__ == "__main__":
    main()
