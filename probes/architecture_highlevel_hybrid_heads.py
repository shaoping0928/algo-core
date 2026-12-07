"""Stage-conditioned continuous heads on top of the hybrid transition."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_hybrid import (
    _basis,
    _continuous,
    _continuous_global,
    _fit_ridge,
    _onehot,
    _predict,
    _stage_classifier,
)
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
MIN_HEAD_ROWS = 20


def _softmax(scores):
    scores = np.asarray(scores, dtype=float)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _classifier_scores(train, test, names, stages):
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
    actual = np.argmax(_onehot(test, stages, "dst_stage"), axis=1)
    return scores, actual


def _fit_global(train, names, stages):
    X = np.column_stack([
        _basis(train, names),
        np.asarray([[row["action"]] for row in train], dtype=float),
        _onehot(train, stages, "src_stage"),
    ])
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    return _fit_ridge(X, Y)


def _fit_local(train_rows, names, stages):
    X = np.column_stack([
        _basis(train_rows, names),
        np.asarray([[row["action"]] for row in train_rows], dtype=float),
        _onehot(train_rows, stages, "src_stage"),
    ])
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train_rows])
    return _fit_ridge(X, Y)


def _eval_with_heads(train, test, names, stages, labels, group_key):
    global_model = _fit_global(train, names, stages)
    groups = {}
    for stage in stages:
        local_rows = [row for row in train if str(row[group_key]) == stage]
        if len(local_rows) >= MIN_HEAD_ROWS:
            groups[stage] = _fit_local(local_rows, names, stages)
    pred = np.zeros((len(test), 6), dtype=float)
    used = []
    for idx, row in enumerate(test):
        label = stages[int(labels[idx])]
        model = groups.get(label, global_model)
        if label in groups:
            used.append(label)
        X = np.column_stack([
            _basis([row], names),
            [[float(row["action"])]],
            _onehot([row], stages, "src_stage"),
        ])
        pred[idx] = _predict(model, X)[0]
    actual = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    train_y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    var = np.var(train_y, axis=0) + 1e-8
    per_dim = np.mean((pred - actual) ** 2, axis=0) / var
    return {
        "nmse": float(np.mean(per_dim)),
        "per_dim": [float(item) for item in per_dim],
        "heads": sorted(groups),
    }


def _eval_soft(train, test, names, stages, probabilities):
    X_train = np.column_stack([
        _basis(train, names),
        np.asarray([[row["action"]] for row in train], dtype=float),
        _onehot(train, stages, "src_stage"),
        _onehot(train, stages, "dst_stage"),
    ])
    Y_train = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    model = _fit_ridge(X_train, Y_train)
    X_test = np.column_stack([
        _basis(test, names),
        np.asarray([[row["action"]] for row in test], dtype=float),
        _onehot(test, stages, "src_stage"),
        probabilities,
    ])
    Y_test = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    pred = _predict(model, X_test)
    var = np.var(Y_train, axis=0) + 1e-8
    per_dim = np.mean((pred - Y_test) ** 2, axis=0) / var
    return {
        "nmse": float(np.mean(per_dim)),
        "per_dim": [float(item) for item in per_dim],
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
    names, _path = _select_shared(train, val, _names(width))
    stages = sorted(
        {str(row["src_stage"]) for row in train}
        | {str(row["dst_stage"]) for row in train}
    )
    scores, actual = _classifier_scores(train, test, names, stages)
    predicted = np.argmax(scores, axis=1)
    probabilities = _softmax(scores)
    print(
        "transitions=%d train=%d val=%d test=%d basis=%d stages=%s"
        % (len(transitions), len(train), len(val), len(test), len(names), stages),
        flush=True,
    )
    print(
        "stage_accuracy=%.3f"
        % float(np.mean(predicted == actual)),
        flush=True,
    )
    global_model = _continuous_global(train, test, names, stages)
    predicted_onehot = _continuous(
        train, test, names, stages, predicted,
    )
    oracle_onehot = _continuous(
        train, test, names, stages, actual,
    )
    predicted_head = _eval_with_heads(
        train, test, names, stages, predicted, "dst_stage",
    )
    oracle_head = _eval_with_heads(
        train, test, names, stages, actual, "dst_stage",
    )
    src_labels = np.argmax(
        _onehot(test, stages, "src_stage"), axis=1,
    )
    source_head = _eval_with_heads(
        train, test, names, stages, src_labels, "src_stage",
    )
    soft = _eval_soft(
        train, test, names, stages, probabilities,
    )
    reports = {
        "global": {
            "nmse": global_model[0],
            "per_dim": global_model[1],
        },
        "predicted_onehot": {
            "nmse": predicted_onehot[0],
            "per_dim": predicted_onehot[1],
        },
        "oracle_onehot": {
            "nmse": oracle_onehot[0],
            "per_dim": oracle_onehot[1],
        },
        "predicted_dst_head": predicted_head,
        "oracle_dst_head": oracle_head,
        "source_head": source_head,
        "soft_stage": soft,
    }
    for label, report in reports.items():
        print(
            "%s nmse=%.4f per_dim=%s heads=%s"
            % (
                label, report["nmse"],
                [round(item, 4) for item in report["per_dim"]],
                report.get("heads"),
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_hybrid_heads.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": names,
        "stages": stages,
        "stage_accuracy": float(np.mean(predicted == actual)),
        "reports": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
