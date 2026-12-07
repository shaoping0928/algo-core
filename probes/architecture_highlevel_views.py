"""Per-view high-level feature selection.

Each low-level target dimension is treated as one view.  For every view the
probe selects a context-free segment feature subset by held-out transition
error, so different views may use different features and dimensions.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import (
    _feature_dict,
    _feature_names,
    _leakage,
    _split,
)
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4


def _design(rows, names):
    columns = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ]
    columns.append(np.asarray([row["action"] for row in rows], dtype=float))
    return np.column_stack(columns)


def _fit_target(train, names, target_dim):
    X = _design(train, names)
    Y = np.asarray(
        [float(row["next"][target_dim]) for row in train], dtype=float,
    )[:, None]
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _evaluate_target(train, eval_rows, names, target_dim):
    mean_x, mean_y, weights = _fit_target(train, names, target_dim)
    X = _design(eval_rows, names)
    Y = np.asarray(
        [float(row["next"][target_dim]) for row in eval_rows], dtype=float,
    )[:, None]
    pred = (X - mean_x) @ weights + mean_y
    residual = Y - pred
    train_y = np.asarray(
        [float(row["next"][target_dim]) for row in train], dtype=float,
    )
    var = float(np.var(train_y)) + 1e-8
    nmse = float(np.mean(residual ** 2) / var)
    return nmse, residual


def _select(train, val, names, target_dim):
    selected = []
    baseline, _ = _evaluate_target(train, val, selected, target_dim)
    current = baseline
    path = []
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            nmse, _ = _evaluate_target(
                train, val, selected + [name], target_dim,
            )
            scores.append((nmse, name))
        scores.sort()
        best_nmse, best_name = scores[0]
        if best_nmse >= current - MIN_GAIN:
            break
        selected.append(best_name)
        current = best_nmse
        path.append({
            "dim": len(selected),
            "added": best_name,
            "val_nmse": float(best_nmse),
        })
    return selected, baseline, path


def main():
    bridge, replay = _collect_bridge()
    transitions = _segments(bridge, replay)
    segmentation = "cuts"
    if len(transitions) < 20:
        transitions = _window_segments(replay)
        segmentation = "windows"
    width = int(bridge._obs_dim)
    for row in transitions:
        row["features"] = _feature_dict(row, width)
    train, val, test = _split(transitions)
    names = _feature_names(width)
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d bank=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(names),
        ),
        flush=True,
    )
    train_val = train + val
    views = []
    for target_dim in range(width):
        selected, baseline, path = _select(train, val, names, target_dim)
        test_nmse, residual = _evaluate_target(
            train_val, test, selected, target_dim,
        )
        full_nmse, _ = _evaluate_target(
            train_val, test, names, target_dim,
        )
        report = {
            "target_dim": int(target_dim),
            "selected": selected,
            "dim": len(selected),
            "action_only_val_nmse": float(baseline),
            "val_nmse": float(path[-1]["val_nmse"]) if path else baseline,
            "test_nmse": float(test_nmse),
            "full_bank_test_nmse": float(full_nmse),
            "leakage": _leakage(
                train_val, test, selected, residual, width,
            ),
            "path": path,
        }
        views.append(report)
        print(
            "view=%d dim=%d test=%.4f full=%.4f action_only=%.4f selected=%s"
            % (
                target_dim, len(selected), test_nmse, full_nmse, baseline,
                selected,
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_views.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "views": views,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
