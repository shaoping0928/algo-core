"""Summarise the chained-depth policy portfolio runs."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np


def _load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    seed = int(rows[0]["train_seed"])
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    portfolio = data.get("portfolio") or []
    summary = portfolio[0]["summary"] if portfolio else {}
    events = portfolio[0]["events"] if portfolio else []
    selections = Counter(event.get("selected") for event in events)
    return seed, dict(
        mean=float(frames.mean()),
        median=float(np.median(frames)),
        capped=int(np.sum(frames >= 5000)),
        selections=dict(selections),
        summary=summary,
        blocks=(summary or {}).get("blocks", []),
    )


def _reference(path):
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
    args = parser.parse_args()

    ref = _reference(args.reference) if args.reference else {}
    rows = []
    for path in args.reports:
        seed, stats = _load(path)
        rows.append((seed, stats))
    rows.sort()

    print("seed | 0.65 ref | portfolio | d(ref) | median | capped | selections")
    for seed, stats in rows:
        r = ref.get(seed)
        print(
            " %4d | %8s | %9.1f | %+6s | %6.1f | %6d | %s"
            % (
                seed,
                "-" if r is None else "%.1f" % r,
                stats["mean"],
                "-" if r is None else "%+.0f" % (stats["mean"] - r),
                stats["median"],
                stats["capped"],
                stats["selections"],
            )
        )

    print("\narm survival means from the portfolio summary")
    for seed, stats in rows:
        arms = (stats["summary"] or {}).get("arms", {})
        print(" seed %d: %s" % (
            seed,
            ", ".join(
                "%s=%s" % (name, arm.get("survival_mean"))
                for name, arm in sorted(arms.items())
            ),
        ))

    print("\nblock sequence (block:arm(mean)[W/L])")
    for seed, stats in rows:
        sequence = ", ".join(
            "%d:%s(%s)%s"
            % (
                block.get("block"), block.get("arm"),
                block.get("mean_frames"),
                "" if block.get("win") is None
                else ("W" if block.get("win") else "L"),
            )
            for block in stats["blocks"]
        )
        print(" seed %d: %s" % (seed, sequence))

    if ref:
        deltas = [
            (seed, stats["mean"] - ref[seed])
            for seed, stats in rows if seed in ref
        ]
        positive = sum(1 for _, delta in deltas if delta > 0)
        print("\nportfolio vs 0.65: %d/%d positive | %s" % (
            positive, len(deltas),
            ", ".join("%d:%+.0f" % pair for pair in deltas),
        ))


if __name__ == "__main__":
    main()
