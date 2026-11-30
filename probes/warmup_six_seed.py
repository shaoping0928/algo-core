"""Compare the low-threshold plus forced-warmup arm against 0.65 and 0.15."""
import argparse
import json
from collections import defaultdict

import numpy as np


def _load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    seed = int(rows[0]["train_seed"])
    frames = np.asarray([row["frames"] for row in rows], dtype=float)
    events = None
    for item in data.get("online_trace") or []:
        if int(item.get("seed", -1)) == seed:
            events = item.get("events")
            break
    sustained = None
    active_fraction = None
    if events:
        active = [bool(event.get("adaptive_active")) for event in events]
        active_fraction = float(sum(active)) / max(1, len(active))
        for index in range(len(active)):
            if all(active[index:]):
                sustained = index + 1
                break
    return seed, dict(
        mean=float(frames.mean()),
        median=float(np.median(frames)),
        capped=int(np.sum(frames >= 5000)),
        sustained=sustained,
        active_fraction=active_fraction,
    )


def _reference(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    grouped = defaultdict(list)
    for row in data["rows"]:
        grouped[int(row["train_seed"])].append(float(row["frames"]))
    return {seed: float(np.mean(values)) for seed, values in grouped.items()}


def _direction(name, base, other, seeds):
    deltas = []
    for seed in seeds:
        if seed in base and seed in other:
            deltas.append((seed, other[seed] - base[seed]))
    positive = sum(1 for _, delta in deltas if delta > 0)
    print(
        "  %s: %d/%d positive | %s"
        % (name, positive, len(deltas),
           ", ".join("%d:%+.0f" % (seed, delta) for seed, delta in deltas))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-reports", nargs="+", required=True)
    parser.add_argument("--plain-reports", nargs="+", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--warm-label", default="0.15+W20")
    args = parser.parse_args()

    warm = {}
    for path in args.warm_reports:
        seed, stats = _load(path)
        warm[seed] = stats
    plain = {}
    for path in args.plain_reports:
        seed, stats = _load(path)
        plain[seed] = stats["mean"]
    ref = _reference(args.reference)
    seeds = sorted(warm)

    print("seed | 0.65 ref | 0.15 plain | %s | d(ref) | d(plain) | sustained | active"
          % args.warm_label)
    for seed in seeds:
        stats = warm[seed]
        r = ref.get(seed)
        p = plain.get(seed)
        print(
            " %4d | %8.1f | %10.1f | %8.1f | %+6.0f | %+8.0f | %9s | %6.2f"
            % (
                seed,
                -1.0 if r is None else r,
                -1.0 if p is None else p,
                stats["mean"],
                0.0 if r is None else stats["mean"] - r,
                0.0 if p is None else stats["mean"] - p,
                stats["sustained"],
                -1.0 if stats["active_fraction"] is None
                else stats["active_fraction"],
            )
        )

    warm_means = {seed: warm[seed]["mean"] for seed in seeds}
    print("\ndirection counts")
    _direction("%s vs 0.65" % args.warm_label, ref, warm_means, seeds)
    _direction("%s vs 0.15" % args.warm_label, plain, warm_means, seeds)

    print("\naggregate over common seeds")
    common = [seed for seed in seeds if seed in ref and seed in plain]
    print("  0.65:        %.1f" % float(np.mean([ref[s] for s in common])))
    print("  0.15:        %.1f" % float(np.mean([plain[s] for s in common])))
    print("  %-11s %.1f"
          % (args.warm_label + ":", float(np.mean([warm_means[s] for s in common]))))


if __name__ == "__main__":
    main()
