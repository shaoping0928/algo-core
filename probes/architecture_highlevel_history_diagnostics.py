"""Test whether one segment of history explains the hard view.

Compares a current-basis transition model with a model that also receives the
previous segment's basis features.  History is only used as high-level state
context, never raw low-level context.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2


def _matrix(rows, basis, use_history=False):
    columns = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in basis
    ]
    if use_history:
        columns.extend([
            np.asarray([row["history"][name] for row in rows], dtype=float)
            for name in basis
        ])
    columns.append(np.asarray([row["action"] for row in rows], dtype=float))
    return np.column_stack(columns)


def _fit_predict(train, test, basis, use_history):
    X = _matrix(train, basis, use_history)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    X_test = _matrix(test, basis, use_history)
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = (X_test - mean_x) @ weights + mean_y
    var = np.var(Y, axis=0) + 1e-8
    per_dim = np.mean((pred - Y_test) ** 2, axis=0) / var
    return float(np.mean(per_dim)), [float(item) for item in per_dim]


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
        row["next_features"] = _values({"series": row["next_series"]}, width)
    grouped = {}
    for row in transitions:
        grouped.setdefault(int(row["episode"]), []).append(row)
    for items in grouped.values():
        items.sort(key=lambda row: int(row["start_step"]))
        previous = None
        for row in items:
            row["history"] = (
                {name: 0.0 for name in row["features"]}
                if previous is None else previous["features"]
            )
            previous = row
    train, val, test = _split(transitions)
    basis, _path = _select_shared(train, val, _names(width))
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d basis=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(basis),
        ),
        flush=True,
    )
    reports = {}
    for label, use_history in (("current", False), ("plus_history", True)):
        overall, per_dim = _fit_predict(train, test, basis, use_history)
        reports[label] = {
            "nmse": overall,
            "per_dim": per_dim,
        }
        print(
            "%s nmse=%.4f per_dim=%s"
            % (label, overall, [round(item, 4) for item in per_dim]),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_history_diagnostics.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": basis,
        "variants": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
