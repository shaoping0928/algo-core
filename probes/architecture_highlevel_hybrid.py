"""Hybrid discrete-stage + continuous-feature transition model.

A stage classifier predicts the destination stage from the current basis and
action; a continuous ridge head then predicts the next feature vector with the
predicted stage one-hot as context.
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


def _basis(rows, names):
    return np.column_stack([
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ])


def _onehot(rows, stages, key):
    output = np.zeros((len(rows), len(stages)), dtype=float)
    index = {name: idx for idx, name in enumerate(stages)}
    for row_idx, row in enumerate(rows):
        col = index.get(str(row[key]))
        if col is not None:
            output[row_idx, col] = 1.0
    return output


def _fit_ridge(X, Y, alpha=RIDGE):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _predict(model, X):
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _stage_classifier(train, test, names, stages):
    X = np.column_stack([
        _basis(train, names),
        np.asarray([[row["action"]] for row in train], dtype=float),
        _onehot(train, stages, "src_stage"),
    ])
    Y = _onehot(train, stages, "dst_stage")
    model = _fit_ridge(X, Y)
    X_test = np.column_stack([
        _basis(test, names),
        np.asarray([[row["action"]] for row in test], dtype=float),
        _onehot(test, stages, "src_stage"),
    ])
    scores = _predict(model, X_test)
    predicted = np.argmax(scores, axis=1)
    actual = np.argmax(_onehot(test, stages, "dst_stage"), axis=1)
    accuracy = float(np.mean(predicted == actual))
    majority = float(np.mean(actual == np.bincount(
        np.argmax(Y, axis=1), minlength=len(stages),
    ).argmax()))
    return {
        "accuracy": accuracy,
        "majority_baseline": majority,
        "predicted": predicted,
        "actual": actual,
        "stages": list(stages),
    }


def _continuous(train, test, names, stages, dst_labels):
    X_train = np.column_stack([
        _basis(train, names),
        np.asarray([[row["action"]] for row in train], dtype=float),
        _onehot(train, stages, "dst_stage"),
        _onehot(train, stages, "src_stage"),
    ])
    Y_train = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    model = _fit_ridge(X_train, Y_train)
    X_test = np.column_stack([
        _basis(test, names),
        np.asarray([[row["action"]] for row in test], dtype=float),
        np.eye(len(stages), dtype=float)[dst_labels],
        _onehot(test, stages, "src_stage"),
    ])
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = _predict(model, X_test)
    var = np.var(Y_train, axis=0) + 1e-8
    per_dim = np.mean((pred - Y_test) ** 2, axis=0) / var
    return float(np.mean(per_dim)), [float(item) for item in per_dim]


def _continuous_global(train, test, names, stages):
    X_train = np.column_stack([
        _basis(train, names),
        np.asarray([[row["action"]] for row in train], dtype=float),
    ])
    Y_train = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    model = _fit_ridge(X_train, Y_train)
    X_test = np.column_stack([
        _basis(test, names),
        np.asarray([[row["action"]] for row in test], dtype=float),
    ])
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = _predict(model, X_test)
    var = np.var(Y_train, axis=0) + 1e-8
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
    train, val, test = _split(transitions)
    names, _path = _select_shared(train, val, _names(width))
    stages = sorted(
        {str(row["src_stage"]) for row in train}
        | {str(row["dst_stage"]) for row in train}
    )
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d basis=%d stages=%s"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(names), stages,
        ),
        flush=True,
    )
    stage_report = _stage_classifier(train, test, names, stages)
    print(
        "stage_accuracy=%.3f majority=%.3f"
        % (stage_report["accuracy"], stage_report["majority_baseline"]),
        flush=True,
    )
    global_nmse, global_dim = _continuous_global(
        train, test, names, stages,
    )
    predicted_nmse, predicted_dim = _continuous(
        train, test, names, stages, stage_report["predicted"],
    )
    actual = np.argmax(_onehot(test, stages, "dst_stage"), axis=1)
    oracle_nmse, oracle_dim = _continuous(
        train, test, names, stages, actual,
    )
    print(
        "global=%.4f per_dim=%s"
        % (global_nmse, [round(item, 4) for item in global_dim]),
        flush=True,
    )
    print(
        "predicted_dst=%.4f per_dim=%s"
        % (predicted_nmse, [round(item, 4) for item in predicted_dim]),
        flush=True,
    )
    print(
        "oracle_dst=%.4f per_dim=%s"
        % (oracle_nmse, [round(item, 4) for item in oracle_dim]),
        flush=True,
    )
    out = ROOT / "results" / "highlevel_hybrid.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": names,
        "stages": stages,
        "stage_classifier": {
            "accuracy": stage_report["accuracy"],
            "majority_baseline": stage_report["majority_baseline"],
        },
        "global": {"nmse": global_nmse, "per_dim": global_dim},
        "predicted_dst": {
            "nmse": predicted_nmse, "per_dim": predicted_dim,
        },
        "oracle_dst": {"nmse": oracle_nmse, "per_dim": oracle_dim},
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
