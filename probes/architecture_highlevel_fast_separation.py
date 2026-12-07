"""Compare a shared slow-state basis with and without the fast view."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_hybrid_heads import _eval_with_heads
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4


def _matrix(rows, names):
    parts = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ]
    parts.append(np.asarray([[row["action"]] for row in rows], dtype=float))
    return np.column_stack(parts)


def _evaluate_subset(train, eval_rows, names, target_dims):
    X = _matrix(train, names)
    Y = np.column_stack([
        np.asarray([row["next"][dim] for row in train], dtype=float)
        for dim in target_dims
    ])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    X_test = _matrix(eval_rows, names)
    Y_test = np.column_stack([
        np.asarray([row["next"][dim] for row in eval_rows], dtype=float)
        for dim in target_dims
    ])
    pred = (X_test - mean_x) @ weights + mean_y
    var = np.var(Y, axis=0) + 1e-8
    per_dim = np.mean((pred - Y_test) ** 2, axis=0) / var
    return float(np.mean(per_dim)), per_dim


def _select_subset(train, val, names, target_dims):
    selected = []
    current, _ = _evaluate_subset(train, val, selected, target_dims)
    path = []
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            nmse, _ = _evaluate_subset(
                train, val, selected + [name], target_dims,
            )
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


def _evaluate_all(train, test, names, width):
    nmse, per_dim = _evaluate_subset(
        train, test, names, list(range(width)),
    )
    return {
        "nmse": float(nmse),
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
    names = _names(width)
    slow_dims = [dim for dim in range(width) if dim != 1]
    all_basis, _ = _select_shared(train, val, names)
    slow_basis, slow_path = _select_subset(
        train, val, names, slow_dims,
    )
    stages = sorted(
        {str(row["src_stage"]) for row in train}
        | {str(row["dst_stage"]) for row in train}
    )
    print(
        "transitions=%d train=%d val=%d test=%d all_basis=%d slow_basis=%d"
        % (
            len(transitions), len(train), len(val), len(test),
            len(all_basis), len(slow_basis),
        ),
        flush=True,
    )
    print("all_basis=%s" % all_basis, flush=True)
    print("slow_basis=%s" % slow_basis, flush=True)
    print("slow_path=%s" % json.dumps(slow_path), flush=True)

    results = {}
    for label, basis in (("all", all_basis), ("slow", slow_basis)):
        global_report = _evaluate_all(train, test, basis, width)
        source_report = _eval_with_heads(
            train, test, basis, stages,
            np.argmax(
                np.eye(len(stages))[[
                    stages.index(str(row["src_stage"])) for row in test
                ]], axis=1,
            ),
            "src_stage",
        )
        results[label] = {
            "basis": basis,
            "global": global_report,
            "source_head": source_report,
        }
        print(
            "%s global=%.4f per_dim=%s"
            % (
                label, global_report["nmse"],
                [round(item, 4) for item in global_report["per_dim"]],
            ),
            flush=True,
        )
        print(
            "%s source_head=%.4f per_dim=%s"
            % (
                label, source_report["nmse"],
                [round(item, 4) for item in source_report["per_dim"]],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_fast_separation.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "slow_dims": slow_dims,
        "results": results,
        "slow_path": slow_path,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
