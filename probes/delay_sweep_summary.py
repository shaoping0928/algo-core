"""Summarise a forced adaptive warmup sweep for one seed."""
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
    events = None
    for item in data.get("online_trace") or []:
        if int(item.get("seed", -1)) == int(seed):
            events = item.get("events")
            break
    refit = None
    for item in data.get("world_refit") or []:
        if int(item.get("seed", -1)) == int(seed):
            refit = item.get("census")
            break
    return data, rows, events or [], refit


def _sustained(events):
    active = [bool(event.get("adaptive_active")) for event in events]
    for index in range(len(active)):
        if all(active[index:]):
            return index + 1
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--cap", type=float, default=5000.0)
    args = parser.parse_args()

    table = []
    for path in args.reports:
        data, rows, events, refit = _load(path, args.seed)
        if not rows:
            continue
        frames = np.asarray([row["frames"] for row in rows], dtype=float)
        active = [event for event in events if event.get("adaptive_active")]
        refit_ep = (
            refit.get("episodes_seen")
            if refit is not None and refit.get("refitted") else None
        )
        gain = refit.get("last_rel_gain") if refit is not None else None
        table.append(dict(
            k=int((data.get("config") or {}).get("adaptive_min_episodes", 0)),
            metal=float((data.get("config") or {}).get("chain_meta_lcb", 0.0)),
            mean=float(frames.mean()),
            median=float(np.median(frames)),
            capped=int(np.sum(frames >= args.cap)),
            first_cap=next(
                (i + 1 for i, value in enumerate(frames) if value >= args.cap),
                None,
            ),
            active_fraction=float(len(active)) / max(1, len(events)),
            sustained=_sustained(events),
            refit=refit_ep,
            gain=gain,
        ))
    table.sort(key=lambda item: item["k"])

    print("k | mean | median | capped | first_cap | active_frac | sustained | refit | gain")
    for row in table:
        print(
            " %3d | %6.1f | %6.1f | %6d | %9s | %11.2f | %9s | %5s | %s"
            % (
                row["k"], row["mean"], row["median"], row["capped"],
                row["first_cap"], row["active_fraction"], row["sustained"],
                row["refit"], row["gain"],
            )
        )


if __name__ == "__main__":
    main()
