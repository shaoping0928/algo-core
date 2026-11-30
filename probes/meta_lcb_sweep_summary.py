"""Summarise a meta-LCB sweep from several single-seed reports.

Each report is read for its configured ``chain_meta_lcb``, the seed's episode
rows, the first adaptive unlock and the world-refit outcome.
"""
import argparse
import json

import numpy as np


def _load(path, seed):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    rows = sorted(
        (row for row in data["rows"] if int(row["train_seed"]) == int(seed)),
        key=lambda row: int(row["eval_seed"]),
    )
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
    return data, rows, refit, events


def _first_active(events):
    if not events:
        return None
    for event in events:
        if event.get("adaptive_active"):
            return event["episode"]
    return None


def _first_cap(rows, cap):
    for index, row in enumerate(rows, start=1):
        if int(row["frames"]) >= cap:
            return index
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--cap", type=float, default=5000.0)
    args = parser.parse_args()

    print("meta_lcb | mean | median | p90 | capped | passes | unlock | refit | gain")
    for path in args.reports:
        data, rows, refit, events = _load(path, args.seed)
        if not rows:
            continue
        frames = np.asarray([row["frames"] for row in rows], dtype=float)
        passes = int(sum(int(row["passes"]) for row in rows))
        meta = (data.get("config") or {}).get("chain_meta_lcb")
        refit_ep = (
            refit.get("episodes_seen")
            if refit is not None and refit.get("refitted") else None
        )
        gain = refit.get("last_rel_gain") if refit is not None else None
        print(
            " %.2f | %6.1f | %6.1f | %5.0f | %4d | %5d | %5s | %5s | %s"
            % (
                -1.0 if meta is None else float(meta),
                float(frames.mean()), float(np.median(frames)),
                float(np.quantile(frames, 0.90)),
                int(np.sum(frames >= args.cap)), passes,
                _first_active(events), refit_ep, gain,
            )
        )


if __name__ == "__main__":
    main()
