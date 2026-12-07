"""Compare a shared high-level state basis with per-view feature sets.

The shared basis is selected by average held-out one-step error across all
low-level target views.  It is then evaluated per view, including two-step
rollout and a return-to-go value head, and compared with the per-view feature
sets from the previous experiment.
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
from probes.architecture_highlevel_transition_eval import (
    _feature_rollout,
    _value_head,
    _value_map,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4


def _fit_shared(train, names):
    X = _design(train, names)
    Y = np.vstack([
        np.asarray(row["next"], dtype=float) for row in train
    ])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights, np.var(Y, axis=0) + 1e-8


def _evaluate_shared(train, eval_rows, names):
    mean_x, mean_y, weights, var = _fit_shared(train, names)
    X = _design(eval_rows, names)
    Y = np.vstack([
        np.asarray(row["next"], dtype=float) for row in eval_rows
    ])
    pred = (X - mean_x) @ weights + mean_y
    residual = Y - pred
    per_dim = np.mean(residual ** 2, axis=0) / var
    return float(np.mean(per_dim)), residual


def _select_shared(train, val, names):
    selected = []
    current, _ = _evaluate_shared(train, val, selected)
    path = []
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            nmse, _ = _evaluate_shared(train, val, selected + [name])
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
    return selected, path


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
    shared, path = _select_shared(train, val, names)
    shared_test, _ = _evaluate_shared(train_val, test, shared)
    full_test, _ = _evaluate_shared(train_val, test, names)
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d bank=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(names),
        ),
        flush=True,
    )
    print(
        "shared_dim=%d shared_test=%.4f full_test=%.4f shared=%s"
        % (len(shared), shared_test, full_test, shared),
        flush=True,
    )
    print("shared_path=" + json.dumps(path), flush=True)

    views = []
    for target_dim in range(width):
        per_view, _baseline, _per_path = _select(
            train, val, names, target_dim,
        )
        per_test, _ = _evaluate(
            train_val, test, per_view, target_dim,
        )
        shared_view, shared_residual = _evaluate(
            train_val, test, shared, target_dim,
        )
        action_only, _ = _evaluate(train_val, test, [], target_dim)
        per_rollout = _feature_rollout(train_val, test, per_view)
        shared_rollout = _feature_rollout(train_val, test, shared)
        per_value = _value_head(train_val, test, per_view, value_map)
        shared_value = _value_head(train_val, test, shared, value_map)
        view = {
            "target_dim": int(target_dim),
            "per_view": per_view,
            "per_dim": len(per_view),
            "per_test": float(per_test),
            "shared_test": float(shared_view),
            "action_only_test": float(action_only),
            "shared_leakage": _leakage(
                train_val, test, shared, names, shared_residual,
            ),
            "per_rollout2": None if per_rollout[1] is None else float(per_rollout[1]),
            "shared_rollout2": (
                None if shared_rollout[1] is None else float(shared_rollout[1])
            ),
            "per_value": per_value,
            "shared_value": shared_value,
        }
        views.append(view)
        print(
            "view=%d per_dim=%d per=%.4f shared=%.4f action=%.4f "
            "per_roll=%s shared_roll=%s per_value=%s shared_value=%s"
            % (
                target_dim, len(per_view), per_test, shared_view, action_only,
                None if per_rollout[1] is None else "%.4f" % per_rollout[1],
                None if shared_rollout[1] is None else "%.4f" % shared_rollout[1],
                None if per_value is None else "%.4f" % per_value["nmse"],
                None if shared_value is None else "%.4f" % shared_value["nmse"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_shared_basis.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "shared": shared,
        "shared_dim": len(shared),
        "shared_test": shared_test,
        "full_test": full_test,
        "path": path,
        "views": views,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
