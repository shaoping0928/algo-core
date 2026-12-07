"""Per-view selection with temporal and cross-dimension segment features."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4


def _names(width):
    names = []
    for dim in range(width):
        names.extend([
            "mean_%d" % dim, "std_%d" % dim, "delta_%d" % dim,
            "range_%d" % dim, "slope_%d" % dim, "mean_abs_%d" % dim,
            "diff_std_%d" % dim, "mean_diff_%d" % dim, "diff_range_%d" % dim,
        ])
    for first in range(width):
        for second in range(first + 1, width):
            names.append("diff_%d_%d" % (first, second))
    return names


def _values(row, width):
    series = np.asarray(row["series"], dtype=float)
    mean = series.mean(axis=0)
    delta = series[-1] - series[0]
    span = series.max(axis=0) - series.min(axis=0)
    slope = np.asarray([
        np.polyfit(np.arange(len(series)), series[:, dim], 1)[0]
        for dim in range(width)
    ])
    diffs = np.diff(series, axis=0) if len(series) > 1 else np.zeros((0, width))
    diff_std = diffs.std(axis=0) if len(diffs) else np.zeros(width)
    mean_diff = diffs.mean(axis=0) if len(diffs) else np.zeros(width)
    diff_range = (
        diffs.max(axis=0) - diffs.min(axis=0) if len(diffs) else np.zeros(width)
    )
    values = {}
    for dim in range(width):
        values["mean_%d" % dim] = float(mean[dim])
        values["std_%d" % dim] = float(series[:, dim].std())
        values["delta_%d" % dim] = float(delta[dim])
        values["range_%d" % dim] = float(span[dim])
        values["slope_%d" % dim] = float(slope[dim])
        values["mean_abs_%d" % dim] = float(np.mean(np.abs(series[:, dim])))
        values["diff_std_%d" % dim] = float(diff_std[dim])
        values["mean_diff_%d" % dim] = float(mean_diff[dim])
        values["diff_range_%d" % dim] = float(diff_range[dim])
    for first in range(width):
        for second in range(first + 1, width):
            values["diff_%d_%d" % (first, second)] = float(
                mean[first] - mean[second]
            )
    return values


def _design(rows, names):
    columns = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ]
    columns.append(np.asarray([row["action"] for row in rows], dtype=float))
    return np.column_stack(columns)


def _fit(train, names, target_dim):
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


def _evaluate(train, eval_rows, names, target_dim):
    mean_x, mean_y, weights = _fit(train, names, target_dim)
    X = _design(eval_rows, names)
    Y = np.asarray(
        [float(row["next"][target_dim]) for row in eval_rows], dtype=float,
    )[:, None]
    residual = Y - ((X - mean_x) @ weights + mean_y)
    train_y = np.asarray(
        [float(row["next"][target_dim]) for row in train], dtype=float,
    )
    var = float(np.var(train_y)) + 1e-8
    return float(np.mean(residual ** 2) / var), residual


def _leakage(train, eval_rows, selected, all_names, residual):
    omitted = [name for name in all_names if name not in selected]
    score = residual.mean(axis=1)
    leaks = []
    for name in omitted:
        values = np.asarray(
            [row["features"][name] for row in eval_rows], dtype=float,
        )
        if np.std(values) < 1e-8:
            continue
        corr = float(np.corrcoef(score, values)[0, 1])
        if np.isfinite(corr):
            leaks.append((abs(corr), name, corr))
    leaks.sort(reverse=True)
    return leaks[:5]


def _select(train, val, names, target_dim):
    selected = []
    baseline, _ = _evaluate(train, val, selected, target_dim)
    current = baseline
    path = []
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            nmse, _ = _evaluate(train, val, selected + [name], target_dim)
            scores.append((nmse, name))
        scores.sort()
        best_nmse, best_name = scores[0]
        if best_nmse >= current - MIN_GAIN:
            break
        selected.append(best_name)
        current = best_nmse
        path.append({
            "dim": len(selected), "added": best_name,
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
        row["features"] = _values(row, width)
    train, val, test = _split(transitions)
    names = _names(width)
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
        test_nmse, residual = _evaluate(
            train_val, test, selected, target_dim,
        )
        full_nmse, _ = _evaluate(train_val, test, names, target_dim)
        report = {
            "target_dim": int(target_dim),
            "selected": selected,
            "dim": len(selected),
            "action_only_val_nmse": float(baseline),
            "test_nmse": float(test_nmse),
            "full_bank_test_nmse": float(full_nmse),
            "leakage": _leakage(
                train_val, test, selected, names, residual,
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
    out = ROOT / "results" / "highlevel_temporal_views.json"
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
