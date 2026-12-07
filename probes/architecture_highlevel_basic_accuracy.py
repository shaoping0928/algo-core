"""Basic hierarchical transition accuracy under multiple episode splits.

This probe deliberately stays at the simplest level: the high-level state is the
segment mean / universal segment features, and the transition is a linear ridge
from the current state (plus action and optionally stage context) to the next
segment mean.  It reports mean and spread over independent episode splits so a
single lucky split is not mistaken for a mechanism gain.

The probe is read-only and uses the admitted StageBridge cuts from
``architecture_highlevel_transition._segments``.
"""

import argparse
import json
import sys
from collections import Counter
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
N_SPLITS = 10


def _design(rows, basis, action, stages, src, dst):
    columns = []
    if basis:
        columns.append(np.column_stack([
            np.asarray([row["features"][name] for row in rows], dtype=float)
            for name in basis
        ]))
    if action:
        columns.append(np.asarray([[row["action"]] for row in rows], dtype=float))
    if src:
        onehot = np.zeros((len(rows), len(stages)), dtype=float)
        index = {label: pos for pos, label in enumerate(stages)}
        for pos, row in enumerate(rows):
            col = index.get(str(row["src_stage"]))
            if col is not None:
                onehot[pos, col] = 1.0
        columns.append(onehot)
    if dst:
        onehot = np.zeros((len(rows), len(stages)), dtype=float)
        index = {label: pos for pos, label in enumerate(stages)}
        for pos, row in enumerate(rows):
            col = index.get(str(row["dst_stage"]))
            if col is not None:
                onehot[pos, col] = 1.0
        columns.append(onehot)
    if not columns:
        return np.zeros((len(rows), 0), dtype=float)
    return np.column_stack(columns)


def _fit(X, Y):
    mean_x = X.mean(axis=0, keepdims=True) if X.size else np.zeros((1, 0))
    mean_y = Y.mean(axis=0, keepdims=True)
    if not X.size:
        return mean_x, mean_y, np.zeros((0, Y.shape[1]))
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    return mean_x, mean_y, np.linalg.solve(gram, Xc.T @ Yc)


def _predict(model, X):
    mean_x, mean_y, weights = model
    if not X.size:
        return np.repeat(mean_y, len(X), axis=0)
    return (X - mean_x) @ weights + mean_y


def _evaluate(train, test, basis, stages, action, src, dst):
    X_train = _design(train, basis, action, stages, src, dst)
    Y_train = np.vstack([row["next"] for row in train])
    X_test = _design(test, basis, action, stages, src, dst)
    Y_test = np.vstack([row["next"] for row in test])
    model = _fit(X_train, Y_train)
    pred = _predict(model, X_test)
    var = np.var(Y_train, axis=0) + 1e-8
    per_view = np.mean((pred - Y_test) ** 2, axis=0) / var
    return float(np.mean(per_view)), [float(item) for item in per_view]


def _run(rows, label):
    width = int(rows[0]["state"].size)
    per_seed = {}
    basis_sizes = []
    basis_counts = Counter()
    for seed in range(N_SPLITS):
        train, val, test = _split(rows, seed=seed)
        # Feature selection is part of the per-split training protocol.
        basis, _path = _select_shared(train, val, _names(width))
        basis_sizes.append(len(basis))
        basis_counts.update(basis)
        stages = sorted(
            {str(row["src_stage"]) for row in train}
            | {str(row["dst_stage"]) for row in train}
        )
        variants = {
            "basis": (True, False, False, False),
            "basis_action": (True, True, False, False),
            "basis_action_src": (True, True, True, False),
            "basis_action_dst_oracle": (True, True, True, True),
            "raw_state_action": (False, True, False, False),
        }
        result = {}
        for name, (use_basis, action, src, dst) in variants.items():
            if use_basis:
                nmse, per_view = _evaluate(
                    train, test, basis, stages, action, src, dst,
                )
            else:
                # Raw 6D mean state, no universal basis.
                X_train = np.column_stack([
                    np.vstack([row["state"] for row in train]),
                    np.asarray([[row["action"]] for row in train], dtype=float),
                ])
                Y_train = np.vstack([row["next"] for row in train])
                X_test = np.column_stack([
                    np.vstack([row["state"] for row in test]),
                    np.asarray([[row["action"]] for row in test], dtype=float),
                ])
                Y_test = np.vstack([row["next"] for row in test])
                pred = _predict(_fit(X_train, Y_train), X_test)
                var = np.var(Y_train, axis=0) + 1e-8
                per_view = np.mean((pred - Y_test) ** 2, axis=0) / var
                nmse = float(np.mean(per_view))
            result[name] = {
                "nmse": float(nmse),
                "per_view": [float(item) for item in per_view],
            }
        result["basis_size"] = len(basis)
        per_seed[seed] = result
        print(
            "%s seed=%d basis=%d global=%.4f +action=%.4f +src=%.4f +dst=%.4f raw=%.4f"
            % (
                label, seed, len(basis), result["basis"]["nmse"],
                result["basis_action"]["nmse"],
                result["basis_action_src"]["nmse"],
                result["basis_action_dst_oracle"]["nmse"],
                result["raw_state_action"]["nmse"],
            ),
            flush=True,
        )
    names = list(per_seed[0].keys())
    summary = {}
    for name in names:
        if name == "basis_size":
            continue
        values = np.asarray([per_seed[seed][name]["nmse"] for seed in range(N_SPLITS)])
        per_view = np.mean(
            np.vstack([per_seed[seed][name]["per_view"] for seed in range(N_SPLITS)]),
            axis=0,
        )
        summary[name] = {
            "nmse": float(np.mean(values)),
            "std": float(np.std(values)),
            "per_view": [float(item) for item in per_view],
        }
    gains = {}
    for first, second in (
        ("basis_action", "basis"),
        ("basis_action_src", "basis_action"),
        ("basis_action_dst_oracle", "basis_action_src"),
    ):
        diff = np.asarray([
            per_seed[seed][first]["nmse"] - per_seed[seed][second]["nmse"]
            for seed in range(N_SPLITS)
        ])
        gains["%s_minus_%s" % (first, second)] = {
            "mean": float(np.mean(diff)),
            "std": float(np.std(diff)),
            "improved_seeds": int(np.sum(diff < 0)),
            "seeds": N_SPLITS,
        }
    return {
        "rows": len(rows),
        "basis_sizes": basis_sizes,
        "basis_frequency": {
            name: int(count) for name, count in basis_counts.most_common()
        },
        "summary": summary,
        "gains": gains,
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=1)
    args = parser.parse_args()
    bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    cuts = _segments(bridge, replay)
    windows = _window_segments(replay)
    width = int(bridge._obs_dim)
    for rows in (cuts, windows):
        for row in rows:
            row["features"] = _values(row, width)
            row["next_features"] = _values(
                {"series": row["next_series"]}, width,
            )
    print(
        "transitions cuts=%d windows=%d" % (len(cuts), len(windows)),
        flush=True,
    )
    cuts_report = _run(cuts, "cuts")
    windows_report = _run(windows, "windows")
    report = {
        "min_cut_gap": int(args.min_cut_gap),
        "width": width,
        "cuts": cuts_report,
        "windows": windows_report,
    }
    suffix = (
        "" if int(args.min_cut_gap) <= 1
        else "_gap%d" % int(args.min_cut_gap)
    )
    out = ROOT / "results" / ("highlevel_basic_accuracy%s.json" % suffix)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
