"""Diagnose whether the high-level transition learner mixes stage identities.

Compares a global model, a model with source-stage one-hot context, a model
with segment duration, and per-stage models.  This is read-only and uses the
shared 13D basis selected on train/val.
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
MIN_STAGE_ROWS = 15


def _basis_matrix(rows, basis):
    return np.column_stack([
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in basis
    ])


def _onehot(rows, names, key):
    onehot = np.zeros((len(rows), len(names)), dtype=float)
    index = {name: idx for idx, name in enumerate(names)}
    for row_idx, row in enumerate(rows):
        col = index.get(str(row[key]))
        if col is not None:
            onehot[row_idx, col] = 1.0
    return onehot


def _design(rows, basis, stages, use_stage, use_duration, use_dst=False):
    parts = [
        _basis_matrix(rows, basis),
        np.asarray([[row["action"]] for row in rows], dtype=float),
    ]
    if use_duration:
        parts.append(np.asarray(
            [[np.log1p(float(row["length"]))] for row in rows], dtype=float,
        ))
    if use_stage:
        parts.append(_onehot(rows, stages, "src_stage"))
    if use_dst:
        parts.append(_onehot(rows, stages, "dst_stage"))
    return np.column_stack(parts)


def _fit_predict(
    train, test, basis, stages, use_stage, use_duration, use_dst=False,
):
    X = _design(train, basis, stages, use_stage, use_duration, use_dst)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    X_test = _design(
        test, basis, stages, use_stage, use_duration, use_dst,
    )
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = (X_test - mean_x) @ weights + mean_y
    return pred, Y_test, Y


def _nmse(pred, actual, train_y):
    var = np.var(train_y, axis=0) + 1e-8
    per_dim = np.mean((pred - actual) ** 2, axis=0) / var
    return float(np.mean(per_dim)), [float(item) for item in per_dim]


def _per_stage(train, test, basis, stages):
    global_pred, actual, train_y = _fit_predict(
        train, test, basis, stages, False, False,
    )
    pred = global_pred.copy()
    used = []
    for stage in stages:
        train_rows = [row for row in train if row["src_stage"] == stage]
        test_idx = [
            idx for idx, row in enumerate(test) if row["src_stage"] == stage
        ]
        if len(train_rows) < MIN_STAGE_ROWS or not test_idx:
            continue
        local_pred, _, _ = _fit_predict(
            train_rows, [test[idx] for idx in test_idx],
            basis, stages, False, False,
        )
        for local_idx, test_idx_value in enumerate(test_idx):
            pred[test_idx_value] = local_pred[local_idx]
        used.append(stage)
    overall, per_dim = _nmse(pred, actual, train_y)
    return overall, per_dim, used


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
    stages = sorted(
        {str(row["src_stage"]) for row in train}
        | {str(row["dst_stage"]) for row in train}
    )
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d basis=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(basis),
        ),
        flush=True,
    )
    print("stages=%s" % stages, flush=True)
    for stage in stages:
        train_n = sum(row["src_stage"] == stage for row in train)
        test_n = sum(row["src_stage"] == stage for row in test)
        durations = [
            float(row["length"]) for row in train if row["src_stage"] == stage
        ]
        print(
            "stage=%s train=%d test=%d duration_mean=%.1f"
            % (stage, train_n, test_n, float(np.mean(durations)) if durations else 0.0),
            flush=True,
        )

    variants = {
        "global": (False, False, False),
        "stage_onehot": (True, False, False),
        "duration": (False, True, False),
        "stage_duration": (True, True, False),
        "stage_dst_oracle": (True, False, True),
    }
    reports = {}
    for name, (use_stage, use_duration, use_dst) in variants.items():
        pred, actual, train_y = _fit_predict(
            train, test, basis, stages, use_stage, use_duration, use_dst,
        )
        overall, per_dim = _nmse(pred, actual, train_y)
        reports[name] = {
            "nmse": overall,
            "per_dim": per_dim,
        }
        print(
            "%s nmse=%.4f per_dim=%s"
            % (name, overall, [round(item, 4) for item in per_dim]),
            flush=True,
        )
    per_stage, per_stage_dim, used = _per_stage(
        train, test, basis, stages,
    )
    reports["per_stage"] = {
        "nmse": per_stage,
        "per_dim": per_stage_dim,
        "used_stages": used,
    }
    print(
        "per_stage nmse=%.4f per_dim=%s used=%s"
        % (per_stage, [round(item, 4) for item in per_stage_dim], used),
        flush=True,
    )
    out = ROOT / "results" / "highlevel_stage_diagnostics.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": basis,
        "stages": stages,
        "variants": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
