"""Test whether cut chatter is responsible for the basic transition error.

The current StageBridge admits every threshold crossing.  This probe compares
the raw cut stream with offline refractory-period filters (keep a cut only when
at least ``gap`` steps have passed since the previous kept cut) and reports
segment lengths, stability and basic one-step accuracy for each variant.

This is a read-only diagnostic.  It does not change StageBridge or the planner.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_boundary_quality import (
    _collect_structure,
    _evaluate_models,
    _reliability,
    _segment_pair_quality,
    _stats,
    _transition_rows,
    _within_segment_stability,
)
from probes.architecture_highlevel_transition import _collect_bridge

GAPS = (0, 2, 3, 5, 8)
N_SPLITS = 10


def _filter_cuts(cuts, gap):
    if gap <= 0:
        return list(cuts)
    kept = []
    last = {}
    for cut in sorted(cuts, key=lambda item: (item["episode"], item["idx"])):
        previous = last.get(cut["episode"], -10 ** 9)
        if cut["idx"] - previous >= gap:
            kept.append(cut)
            last[cut["episode"]] = cut["idx"]
    return kept


def _rebuild(grouped, cuts):
    by_ep = defaultdict(list)
    for cut in cuts:
        by_ep[cut["episode"]].append(cut)
    segments = []
    for ep, items in grouped.items():
        positions = {cut["idx"]: cut["signal"] for cut in by_ep.get(ep, [])}
        current = []
        current_stage = "start"
        start_idx = 0
        for idx, row in enumerate(items):
            current.append(row)
            if idx in positions:
                segments.append({
                    "episode": int(ep),
                    "stage": str(current_stage),
                    "dst_stage": str(positions[idx]),
                    "rows": current,
                    "length": int(len(current)),
                    "accepted": bool(len(current) >= 2),
                    "start_idx": int(start_idx),
                    "end_idx": int(idx),
                    "trailing": False,
                    "obs": np.vstack([
                        np.asarray(item.obs, dtype=float) for item in current
                    ]),
                })
                current = []
                current_stage = positions[idx]
                start_idx = idx + 1
        if current:
            segments.append({
                "episode": int(ep),
                "stage": str(current_stage),
                "dst_stage": None,
                "rows": current,
                "length": int(len(current)),
                "accepted": False,
                "start_idx": int(start_idx),
                "end_idx": int(len(items) - 1),
                "trailing": True,
                "obs": np.vstack([
                    np.asarray(item.obs, dtype=float) for item in current
                ]),
            })
    return segments


def main():
    bridge, replay = _collect_bridge()
    grouped, raw_segments, raw_cuts = _collect_structure(bridge, replay)
    reports = {}
    for gap in GAPS:
        cuts = _filter_cuts(raw_cuts, gap)
        segments = _rebuild(grouped, cuts) if gap else raw_segments
        rows = _transition_rows(segments)
        lengths = np.asarray([
            seg["length"] for seg in segments if not seg["trailing"]
        ])
        basic = _evaluate_models(rows, range(N_SPLITS))
        reliability = _reliability(segments)
        stability = _within_segment_stability(segments)
        pairs = _segment_pair_quality(segments, rows)
        reports[str(gap)] = {
            "gap": gap,
            "cuts": len(cuts),
            "segments": len(segments),
            "accepted_segments": sum(1 for seg in segments if seg["accepted"]),
            "transitions": len(rows),
            "skipped": sum(1 for row in rows if row["skipped"]),
            "episodes_with_transitions": len({row["episode"] for row in rows}),
            "segment_length": {
                "all": _stats(lengths),
                "short_le2_fraction": float(np.mean(lengths <= 2)),
                "short_le5_fraction": float(np.mean(lengths <= 5)),
            },
            "basic": {
                "state": basic["models"]["state"],
                "state_action": basic["models"]["state_action"],
                "state_action_stage": basic["models"]["state_action_stage"],
                "gains": basic["gains"],
            },
            "reliability": {
                "icc": reliability.get("icc"),
                "noise_ratio": reliability.get("noise_ratio"),
            },
            "stability": {
                "mean_half_effect": [
                    item["mean_half_effect"] for item in stability["views"]
                ],
                "mean_linear_r2": [
                    item["mean_linear_r2"] for item in stability["views"]
                ],
            },
            "pair_quality": {
                "boundary": pairs.get("boundary_adjacent"),
                "within_halves": pairs.get("within_segment_halves"),
            },
        }
        print(
            "gap=%d cuts=%d segments=%d transitions=%d short<=2=%.3f "
            "state=%.4f +action=%.4f +stage=%.4f"
            % (
                gap, len(cuts), len(segments), len(rows),
                float(np.mean(lengths <= 2)),
                basic["models"]["state"]["nmse"],
                basic["models"]["state_action"]["nmse"],
                basic["models"]["state_action_stage"]["nmse"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_boundary_cleanup.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
