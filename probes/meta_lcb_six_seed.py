"""Six-seed view of the meta-LCB sweep with direction counts.

Loads the 18 sweep reports (six seeds x three thresholds) and the historical
0.65 reference, prints the matrix, and counts how many seeds move in the same
direction for each threshold comparison.
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def _load_sweep(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    seed = int(rows[0]["train_seed"])
    meta = float((data.get("config") or {}).get("chain_meta_lcb"))
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    return seed, meta, float(frames.mean())


def _load_reference(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    grouped = defaultdict(list)
    for row in data["rows"]:
        grouped[int(row["train_seed"])].append(float(row["frames"]))
    return {seed: float(np.mean(values)) for seed, values in grouped.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--reference", default="")
    parser.add_argument("--ref-meta", type=float, default=0.65)
    args = parser.parse_args()

    table = {}
    metas = set()
    for path in args.reports:
        seed, meta, mean = _load_sweep(path)
        table[(seed, meta)] = mean
        metas.add(meta)
    metas = sorted(metas)

    reference = _load_reference(args.reference) if args.reference else {}
    seeds = sorted({seed for seed, _ in table} | set(reference))

    print("mean frames")
    header = "seed | " + " | ".join("m=%.2f" % meta for meta in metas)
    if reference:
        header += " | m=%.2f(ref)" % args.ref_meta
    print(header)
    for seed in seeds:
        cells = []
        for meta in metas:
            value = table.get((seed, meta))
            cells.append("   -   " if value is None else "%7.1f" % value)
        if reference:
            value = reference.get(seed)
            cells.append("   -   " if value is None else "%7.1f" % value)
        print(" %4d | %s" % (seed, " | ".join(cells)))

    def column(meta):
        return {
            seed: (table.get((seed, meta)) if meta in metas else reference.get(seed))
            for seed in seeds
        }

    columns = {meta: column(meta) for meta in metas}
    if reference:
        columns[args.ref_meta] = {seed: reference.get(seed) for seed in seeds}

    print("\ndirection counts (positive / comparable)")
    pairs = []
    for i, low in enumerate(metas):
        for high in metas[i + 1:]:
            pairs.append((low, high))
    if reference:
        for meta in metas:
            pairs.append((meta, args.ref_meta))

    for low, high in pairs:
        deltas = []
        for seed in seeds:
            a = columns[low].get(seed)
            b = columns[high].get(seed)
            if a is None or b is None:
                continue
            deltas.append((seed, a - b))
        positive = sum(1 for _, delta in deltas if delta > 0)
        print(
            "  %.2f vs %.2f: %d/%d positive | %s"
            % (
                low, high, positive, len(deltas),
                ", ".join("%d:%+.0f" % (seed, delta) for seed, delta in deltas),
            )
        )

    print("\naggregate over common seeds")
    common = [
        seed for seed in seeds
        if all(columns[meta].get(seed) is not None for meta in columns)
    ]
    for meta in metas:
        values = [columns[meta][seed] for seed in common]
        if values:
            print("  m=%.2f: mean %.1f over %d seeds"
                  % (meta, float(np.mean(values)), len(values)))
    if reference:
        values = [reference[seed] for seed in common if seed in reference]
        if values:
            print("  m=%.2f(ref): mean %.1f over %d seeds"
                  % (args.ref_meta, float(np.mean(values)), len(values)))


if __name__ == "__main__":
    main()
