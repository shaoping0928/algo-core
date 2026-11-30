"""Inspect per-episode online update events around a quality transition.

Reads the ``online_trace`` section written by ``--online-trace`` and prints the
first episode at which each online component acts, plus a compact timeline
around the first cap hit.  The trace is diagnostic only; it does not change the
decision stack.
"""
import argparse
import json

import numpy as np


def _first(events, predicate):
    for event in events:
        if predicate(event):
            return event["episode"]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--cap", type=float, default=5000.0)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()

    with open(args.report, encoding="utf-8") as handle:
        data = json.load(handle)
    traces = data.get("online_trace") or []
    events = None
    for item in traces:
        if int(item.get("seed", -1)) == int(args.seed):
            events = item.get("events")
            break
    if not events:
        raise SystemExit("no online trace for seed %d" % args.seed)

    frames = [event["frames"] for event in events]
    first_cap = next(
        (i + 1 for i, value in enumerate(frames) if value >= args.cap), None
    )
    print("seed %d: %d episodes, first cap hit %s"
          % (args.seed, len(events), first_cap))

    signals = [
        ("adaptive_active", lambda e: bool(e.get("adaptive_active"))),
        ("demand_updated", lambda e: bool(e.get("demand_updated"))),
        ("regime_updated", lambda e: bool(e.get("regime_updated"))),
        ("refit_checked", lambda e: (e.get("refit_checks") or 0) > 0),
        ("refit_accepted", lambda e: bool(e.get("refit_accepted"))),
    ]
    print("\nfirst action per signal")
    for name, predicate in signals:
        first = _first(events, predicate)
        print("  %-16s %s" % (name, first))

    if first_cap is None:
        return
    lo = max(0, first_cap - 1 - args.window)
    hi = min(len(events), first_cap + args.window)
    print("\ntimeline (episode | frames | adapt | dem_upd | reg_upd | "
          "refit_chk | refit_ok)")
    for event in events[lo:hi]:
        print(
            "  %4d | %6d | %5s | %7s | %7s | %9s | %8s"
            % (
                event["episode"], event["frames"],
                event.get("adaptive_active"),
                event.get("demand_updated"),
                event.get("regime_updated"),
                event.get("refit_checks"),
                event.get("refit_accepted"),
            )
        )

    window = frames[max(0, first_cap - 11):first_cap - 1]
    after = frames[first_cap - 1:first_cap + 9]
    if window and after:
        print("\nmean before jump %.1f | mean after %.1f"
              % (float(np.mean(window)), float(np.mean(after))))


if __name__ == "__main__":
    main()
