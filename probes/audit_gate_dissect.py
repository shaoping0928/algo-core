"""Dissect the adaptive controller's two gates per episode.

Reads the extended ``online_trace`` fields and separates:
  * stage-gate rejections (stage_ok False: Wilson-LCB below meta_lcb),
  * audit-gate rejections (stage_ok True, audit_ok False: adaptive survival
    below the conservative baseline),
  * accepted adaptive episodes and whether they won their own audit.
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
    events = None
    for item in data.get("online_trace") or []:
        if int(item.get("seed", -1)) == seed:
            events = item.get("events")
            break
    return seed, meta, events or []


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _first(events, predicate):
    for event in events:
        if predicate(event):
            return event["episode"]
    return None


def _sustained(events):
    active = [bool(event.get("adaptive_active")) for event in events]
    for index in range(len(active)):
        if all(active[index:]):
            return index + 1
    return None


def _summary(seed, meta, events):
    stage_fail = [e for e in events if not e.get("adaptive_stage_ok")]
    audit_block = [
        e for e in events
        if e.get("adaptive_stage_ok") and not e.get("adaptive_audit_ok")
    ]
    active = [e for e in events if e.get("adaptive_active")]
    wins = [e for e in active if e.get("adaptive_audit_win") is True]
    losses = [e for e in active if e.get("adaptive_audit_win") is False]
    print(
        "seed %d meta %.2f | n=%d stage_fail=%d audit_block=%d active=%d "
        "(win=%d loss=%d) sustained=%s"
        % (seed, meta, len(events), len(stage_fail), len(audit_block),
           len(active), len(wins), len(losses), _sustained(events))
    )
    print(
        "  mean frames: all %.1f | stage_fail %.1f | audit_block %.1f | "
        "active %.1f | win %.1f | loss %.1f"
        % (
            _mean([e["frames"] for e in events]),
            _mean([e["frames"] for e in stage_fail]),
            _mean([e["frames"] for e in audit_block]),
            _mean([e["frames"] for e in active]),
            _mean([e["frames"] for e in wins]),
            _mean([e["frames"] for e in losses]),
        )
    )
    print(
        "  first stage_ok %s | first audit_block %s | first active %s | "
        "first audit_win %s | first audit_loss %s"
        % (
            _first(events, lambda e: bool(e.get("adaptive_stage_ok"))),
            _first(events, lambda e: e.get("adaptive_stage_ok")
                   and not e.get("adaptive_audit_ok")),
            _first(events, lambda e: bool(e.get("adaptive_active"))),
            _first(events, lambda e: e.get("adaptive_audit_win") is True),
            _first(events, lambda e: e.get("adaptive_audit_win") is False),
        )
    )


def _timeline(events, center, window):
    lo = max(0, center - 1 - window)
    hi = min(len(events), center + window)
    print("  ep | frames | stage | st_lcb | audit | au_lcb | base_med | win")
    for event in events[lo:hi]:
        print(
            "  %3d | %6d | %5s | %6s | %5s | %6s | %8s | %s"
            % (
                event["episode"], event["frames"],
                event.get("adaptive_stage_ok"),
                _fmt(event.get("adaptive_stage_lcb")),
                event.get("adaptive_audit_ok"),
                _fmt(event.get("adaptive_audit_lcb")),
                _fmt(event.get("adaptive_base_median")),
                event.get("adaptive_audit_win"),
            )
        )


def _fmt(value):
    return "-" if value is None else "%.3f" % float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    for path in args.reports:
        seed, meta, events = _load(path)
        if not events:
            continue
        _summary(seed, meta, events)
        sustained = _sustained(events)
        if sustained:
            print("  timeline around sustained unlock")
            _timeline(events, sustained, args.window)
        first_block = _first(
            events,
            lambda e: e.get("adaptive_stage_ok")
            and not e.get("adaptive_audit_ok"),
        )
        if first_block and first_block != sustained:
            print("  timeline around first audit block")
            _timeline(events, first_block, args.window)
        print()


if __name__ == "__main__":
    main()
