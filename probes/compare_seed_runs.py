"""Compare two single-seed runs episode by episode.

Used for counterfactuals such as raising the adaptive-unlock threshold: the
first 51 episodes should match bit for bit, then the curves should diverge at
the episode where the treatment changes.
"""
import argparse
import json

import numpy as np


def _load(path, seed):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = {
        int(row["eval_seed"]): row
        for row in data["rows"]
        if int(row["train_seed"]) == int(seed)
    }
    refit = None
    for item in data.get("world_refit") or []:
        if int(item.get("seed", -1)) == int(seed):
            refit = item.get("census")
            break
    events = None
    for item in data.get("online_trace") or []:
        if int(item.get("seed", -1)) == int(seed):
            events = item.get("events")
            break
    return rows, refit, events


def _first_cap(rows, cap):
    for index, (seed, row) in enumerate(sorted(rows.items()), start=1):
        if int(row["frames"]) >= cap:
            return index, seed
    return None, None


def _first_active(events):
    if not events:
        return None
    for event in events:
        if event.get("adaptive_active"):
            return event["episode"]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--cap", type=float, default=5000.0)
    args = parser.parse_args()

    rows_a, refit_a, events_a = _load(args.a, args.seed)
    rows_b, refit_b, events_b = _load(args.b, args.seed)
    common = sorted(set(rows_a) & set(rows_b))
    print("common episodes: %d" % len(common))

    for label, rows, refit, events in (
        ("A", rows_a, refit_a, events_a),
        ("B", rows_b, refit_b, events_b),
    ):
        frames = [int(rows[seed]["frames"]) for seed in common]
        cap_index, cap_seed = _first_cap(rows, args.cap)
        refit_ep = (
            refit.get("episodes_seen")
            if refit is not None and refit.get("refitted") else None
        )
        print(
            "%s: mean %.1f median %.1f first cap %s (eval %s) "
            "adaptive first %s refit %s"
            % (
                label, np.mean(frames), np.median(frames), cap_index, cap_seed,
                _first_active(events), refit_ep,
            )
        )

    diffs = []
    for index, seed in enumerate(common, start=1):
        delta = int(rows_b[seed]["frames"]) - int(rows_a[seed]["frames"])
        diffs.append((index, seed, delta))
    first_diff = next((item for item in diffs if item[2] != 0), None)
    print("\nfirst differing episode: %s" % (first_diff,))
    print("\nepisode | eval | A frames | B frames | delta")
    start = max(0, (first_diff[0] - 5) if first_diff else 0)
    for index, seed, delta in diffs[start:start + 16]:
        print("  %4d | %4d | %8d | %8d | %+6d"
              % (index, seed, int(rows_a[seed]["frames"]),
                 int(rows_b[seed]["frames"]), delta))


if __name__ == "__main__":
    main()
