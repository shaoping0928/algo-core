"""Validate the opt-in StageBridge cut refractory on the high-level data."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch.stage_bridge import StageBridge
from probes.architecture_highlevel_boundary_quality import (
    _collect_structure,
    _evaluate_models,
    _reliability,
    _stats,
    _transition_rows,
    _within_segment_stability,
)
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
)

N_SPLITS = 10


def _summarize(bridge, replay, label):
    grouped, segments, cuts = _collect_structure(bridge, replay)
    rows = _transition_rows(segments)
    canonical = _segments(bridge, replay)
    lengths = np.asarray([
        seg["length"] for seg in segments if not seg["trailing"]
    ])
    basic = _evaluate_models(rows, range(N_SPLITS))
    stability = _within_segment_stability(segments)
    reliability = _reliability(segments)
    report = {
        "label": label,
        "min_cut_gap": int(bridge.min_cut_gap),
        "diagnostics_min_cut_gap": int(
            bridge.diagnostics().get("min_cut_gap", -1)
        ),
        "cuts": len(cuts),
        "segments": len(segments),
        "accepted_segments": sum(1 for seg in segments if seg["accepted"]),
        "transitions": len(rows),
        "canonical_transitions": len(canonical),
        "skipped": sum(1 for row in rows if row["skipped"]),
        "memory_segments": (
            len(bridge.memory.segments) if bridge.memory is not None else 0
        ),
        "segment_length": {
            "all": _stats(lengths),
            "short_le2_fraction": float(np.mean(lengths <= 2)),
            "short_le5_fraction": float(np.mean(lengths <= 5)),
        },
        "basic": {
            "state": basic["models"]["state"],
            "state_action": basic["models"]["state_action"],
            "state_action_stage": basic["models"]["state_action_stage"],
            "state_action_dst_oracle": basic["models"]["state_action_dst_oracle"],
            "gains": basic["gains"],
        },
        "stability": {
            "mean_half_effect": [
                item["mean_half_effect"] for item in stability["views"]
            ],
            "mean_linear_r2": [
                item["mean_linear_r2"] for item in stability["views"]
            ],
        },
        "reliability": {
            "icc": reliability.get("icc"),
            "noise_ratio": reliability.get("noise_ratio"),
        },
    }
    print(
        "%s gap=%d cuts=%d seg=%d trans=%d canonical=%d memory=%d "
        "short<=2=%.3f state=%.4f +action=%.4f +stage=%.4f"
        % (
            label, report["min_cut_gap"], report["cuts"],
            report["segments"], report["transitions"],
            report["canonical_transitions"], report["memory_segments"],
            report["segment_length"]["short_le2_fraction"],
            report["basic"]["state"]["nmse"],
            report["basic"]["state_action"]["nmse"],
            report["basic"]["state_action_stage"]["nmse"],
        ),
        flush=True,
    )
    return report


def main():
    raw_bridge, replay = _collect_bridge()
    gated_bridge = StageBridge(
        min_separation=0.1, min_support=2, min_cut_gap=2,
    )
    gated_bridge.fit(replay)
    reports = {
        "raw": _summarize(raw_bridge, replay, "raw"),
        "gap2": _summarize(gated_bridge, replay, "gap2"),
    }
    out = ROOT / "results" / "highlevel_min_cut_gap.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
