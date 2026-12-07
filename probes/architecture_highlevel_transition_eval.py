"""Full held-out evaluation of per-view high-level transitions.

Adds unified test baselines, Gaussian NLL/calibration, a two-step
feature-space rollout, and a separate return-to-go value head.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_temporal_views import (
    _design,
    _evaluate,
    _leakage,
    _names,
    _select,
    _values,
)
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
GAMMA = 0.99


def _value_map(replay, gamma=GAMMA):
    grouped = {}
    for row in replay:
        grouped.setdefault(int(row.episode), []).append(row)
    values = {}
    for episode, items in grouped.items():
        items = sorted(items, key=lambda row: int(row.step))
        running = 0.0
        for row in reversed(items):
            running = float(row.signal.dopamine) + gamma * running
            values[(int(episode), int(row.step))] = running
    return values


def _feature_matrix(rows, names):
    columns = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ]
    columns.append(np.asarray([row["action"] for row in rows], dtype=float))
    return np.column_stack(columns)


def _feature_target(rows, names):
    return np.column_stack([
        np.asarray([row["next_features"][name] for row in rows], dtype=float)
        for name in names
    ])


def _fit_ridge(X, Y, alpha=RIDGE):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _feature_rollout(train, test, names):
    X = _feature_matrix(train, names)
    Y = _feature_target(train, names)
    mean_x, mean_y, weights = _fit_ridge(X, Y)
    var = np.mean(np.var(Y, axis=0)) + 1e-8
    Y_test = _feature_target(test, names)
    one = (
        (_feature_matrix(test, names) - mean_x) @ weights + mean_y - Y_test
    ) ** 2
    # One-step feature nmse uses the actual test target.
    one_nmse = float(np.mean(one) / var)
    grouped = {}
    for row in test:
        grouped.setdefault(int(row["episode"]), []).append(row)
    rollout_errors = []
    for items in grouped.values():
        items = sorted(items, key=lambda row: int(row["start_step"]))
        if len(items) < 3:
            continue
        state = np.asarray(
            [items[0]["features"][name] for name in names], dtype=float,
        )[None, :]
        for step in range(1, 3):
            action = float(items[step - 1]["action"])
            design = np.concatenate([state, [[action]]], axis=1)
            pred = (design - mean_x) @ weights + mean_y
            actual = np.asarray(
                [items[step]["features"][name] for name in names],
                dtype=float,
            )[None, :]
            rollout_errors.append((pred - actual) ** 2)
            state = pred
    rollout_nmse = (
        float(np.mean(np.concatenate(rollout_errors)) / var)
        if rollout_errors else None
    )
    return one_nmse, rollout_nmse


def _value_head(train, test, names, values):
    rows = [row for row in train if row.get("value") is not None]
    eval_rows = [row for row in test if row.get("value") is not None]
    if not rows or not eval_rows:
        return None
    X = _feature_matrix(rows, names)
    Y = np.asarray([[row["value"]] for row in rows], dtype=float)
    mean_x, mean_y, weights = _fit_ridge(X, Y)
    X_test = _feature_matrix(eval_rows, names)
    Y_test = np.asarray([[row["value"]] for row in eval_rows], dtype=float)
    pred = (X_test - mean_x) @ weights + mean_y
    residual = Y_test - pred
    var = float(np.var(Y)) + 1e-8
    baseline = float(np.mean((Y_test - np.mean(Y)) ** 2) / var)
    return {
        "nmse": float(np.mean(residual ** 2) / var),
        "mae": float(np.mean(np.abs(residual))),
        "mean_baseline_nmse": baseline,
        "n": int(len(eval_rows)),
    }


def _nll(residual, train_residual, coverage=0.9):
    sigma = float(np.sqrt(np.mean(train_residual ** 2))) + 1e-8
    z = residual / sigma
    nll = float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * z ** 2))
    radius = 1.6448536269514722 * sigma
    return {
        "sigma": sigma,
        "nll": nll,
        "z_std": float(np.std(z)),
        "coverage_90": float(np.mean(np.abs(residual) <= radius)),
    }


def main():
    bridge, replay = _collect_bridge()
    transitions = _segments(bridge, replay)
    segmentation = "cuts"
    if len(transitions) < 20:
        transitions = _window_segments(replay)
        segmentation = "windows"
    width = int(bridge._obs_dim)
    value_map = _value_map(replay)
    for row in transitions:
        row["features"] = _values(row, width)
        row["next_features"] = _values({"series": row["next_series"]}, width)
        row["value"] = value_map.get(
            (int(row["episode"]), int(row["next_start_step"])),
        )
    train, val, test = _split(transitions)
    train_val = train + val
    names = _names(width)
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d bank=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(names),
        ),
        flush=True,
    )

    views = []
    for target_dim in range(width):
        selected, _baseline, _path = _select(train, val, names, target_dim)
        test_nmse, residual = _evaluate(train_val, test, selected, target_dim)
        action_only_test, _ = _evaluate(
            train_val, test, [], target_dim,
        )
        full_test, _ = _evaluate(train_val, test, names, target_dim)
        _, val_residual = _evaluate(train, val, selected, target_dim)
        calibration = _nll(residual[:, 0], val_residual[:, 0])
        one_feature, rollout = _feature_rollout(train_val, test, selected)
        value = _value_head(train_val, test, selected, value_map)
        leakage = _leakage(train_val, test, selected, names, residual)
        view = {
            "target_dim": int(target_dim),
            "selected": selected,
            "dim": len(selected),
            "test_nmse": float(test_nmse),
            "action_only_test_nmse": float(action_only_test),
            "full_bank_test_nmse": float(full_test),
            "feature_one_step_nmse": float(one_feature),
            "feature_rollout2_nmse": (
                None if rollout is None else float(rollout)
            ),
            "calibration": calibration,
            "value": value,
            "leakage": leakage,
        }
        views.append(view)
        print(
            "view=%d dim=%d test=%.4f action=%.4f full=%.4f "
            "rollout2=%s nll=%.3f zstd=%.2f cov=%.2f value=%s"
            % (
                target_dim, len(selected), test_nmse, action_only_test,
                full_test,
                "None" if rollout is None else "%.4f" % rollout,
                calibration["nll"], calibration["z_std"],
                calibration["coverage_90"],
                None if value is None else "%.4f" % value["nmse"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_transition_eval.json"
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
