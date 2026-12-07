"""Compare linear and quadratic transition models on the shared basis."""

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


def _base(rows, basis):
    return np.column_stack([
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in basis
    ])


def _design(rows, basis, quadratic):
    state = _base(rows, basis)
    parts = [state]
    if quadratic:
        parts.append(state ** 2)
        for first in range(state.shape[1]):
            for second in range(first + 1, state.shape[1]):
                parts.append((state[:, first] * state[:, second])[:, None])
    parts.append(np.asarray([row["action"] for row in rows], dtype=float)[:, None])
    return np.column_stack(parts)


def _run(train, test, basis, quadratic):
    X = _design(train, basis, quadratic)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    X_test = _design(test, basis, quadratic)
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = (X_test - mean_x) @ weights + mean_y
    var = np.var(Y, axis=0) + 1e-8
    per_dim = np.mean((pred - Y_test) ** 2, axis=0) / var
    train_pred = (X - mean_x) @ weights + mean_y
    train_per_dim = np.mean((train_pred - Y) ** 2, axis=0) / var
    return {
        "features": int(X.shape[1]),
        "test_nmse": float(np.mean(per_dim)),
        "test_per_dim": [float(item) for item in per_dim],
        "train_nmse": float(np.mean(train_per_dim)),
        "train_per_dim": [float(item) for item in train_per_dim],
    }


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
    for label, quadratic in (("linear", False), ("quadratic", True)):
        report = _run(train, test, basis, quadratic)
        reports[label] = report
        print(
            "%s features=%d train=%.4f test=%.4f per_dim=%s"
            % (
                label, report["features"], report["train_nmse"],
                report["test_nmse"],
                [round(item, 4) for item in report["test_per_dim"]],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_nonlinear_diagnostics.json"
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
