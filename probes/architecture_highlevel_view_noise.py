"""Diagnose noise and temporal consistency of each high-level view."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)


def _corr(left, right):
    if len(left) < 3 or np.std(left) < 1e-8 or np.std(right) < 1e-8:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else 0.0


def main():
    bridge, replay = _collect_bridge()
    transitions = _segments(bridge, replay)
    segmentation = "cuts"
    if len(transitions) < 20:
        transitions = _window_segments(replay)
        segmentation = "windows"
    width = int(bridge._obs_dim)
    for row in transitions:
        row["features"] = _values(row, width)
    train, val, test = _split(transitions)
    names = _names(width)
    grouped = {}
    for row in train:
        grouped.setdefault(int(row["episode"]), []).append(row)
    for items in grouped.values():
        items.sort(key=lambda row: int(row["start_step"]))

    rows = []
    for dim in range(width):
        target = np.asarray([row["next"][dim] for row in train], dtype=float)
        current = np.asarray([row["state"][dim] for row in train], dtype=float)
        within = np.asarray([row["std"][dim] for row in train], dtype=float)
        between = float(np.std(current))
        persistence = float(np.mean((current - target) ** 2) / (np.var(target) + 1e-8))
        correlations = []
        for name in names:
            values = np.asarray(
                [row["features"][name] for row in train], dtype=float,
            )
            correlations.append((abs(_corr(values, target)), name))
        correlations.sort(reverse=True)
        consecutive_current = []
        consecutive_next = []
        for items in grouped.values():
            for first, second in zip(items, items[1:]):
                consecutive_current.append(float(first["state"][dim]))
                consecutive_next.append(float(second["state"][dim]))
        rows.append({
            "view": int(dim),
            "target_std": float(np.std(target)),
            "within_std_mean": float(np.mean(within)),
            "between_std": between,
            "noise_ratio": float(np.mean(within) / (between + 1e-8)),
            "autocorr": _corr(consecutive_current, consecutive_next),
            "persistence_nmse": persistence,
            "best_feature_corr": float(correlations[0][0]) if correlations else 0.0,
            "best_feature": correlations[0][1] if correlations else None,
        })
        entry = rows[-1]
        print(
            "view=%d target_std=%.4f within=%.4f between=%.4f "
            "noise=%.2f autocorr=%.2f persistence=%.3f best_corr=%.2f (%s)"
            % (
                dim, entry["target_std"], entry["within_std_mean"],
                entry["between_std"], entry["noise_ratio"],
                entry["autocorr"], entry["persistence_nmse"],
                entry["best_feature_corr"], entry["best_feature"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_view_noise.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "views": rows,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
