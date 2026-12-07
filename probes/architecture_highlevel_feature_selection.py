"""Select a context-free high-level feature set from a universal feature bank.

The bank contains only features defined for every stage segment: mean, std,
delta (last-first), range, and pairwise differences.  Greedy forward selection
uses a validation split of episodes and stops when held-out transition error
stops improving.  The selected dimension is an outcome, not a constraint.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4


def _feature_names(width):
    names = []
    for dim in range(width):
        names.extend([
            "mean_%d" % dim, "std_%d" % dim,
            "delta_%d" % dim, "range_%d" % dim,
        ])
    for first in range(width):
        for second in range(first + 1, width):
            names.append("diff_%d_%d" % (first, second))
    return names


def _feature_dict(row, width):
    mean = np.asarray(row["state"], dtype=float)
    std = np.asarray(row["std"], dtype=float)
    delta = np.asarray(row["last"], dtype=float) - np.asarray(row["first"], dtype=float)
    span = np.asarray(row["max"], dtype=float) - np.asarray(row["min"], dtype=float)
    values = {}
    for dim in range(width):
        values["mean_%d" % dim] = float(mean[dim])
        values["std_%d" % dim] = float(std[dim])
        values["delta_%d" % dim] = float(delta[dim])
        values["range_%d" % dim] = float(span[dim])
    for first in range(width):
        for second in range(first + 1, width):
            values["diff_%d_%d" % (first, second)] = float(
                mean[first] - mean[second]
            )
    return values


def _split(transitions, seed=0):
    episodes = sorted({row["episode"] for row in transitions})
    rng = np.random.RandomState(seed)
    rng.shuffle(episodes)
    n = len(episodes)
    n_train = max(1, int(0.6 * n))
    n_val = max(1, int(0.2 * n))
    train_eps = set(episodes[:n_train])
    val_eps = set(episodes[n_train:n_train + n_val])
    test_eps = set(episodes[n_train + n_val:])
    return (
        [row for row in transitions if row["episode"] in train_eps],
        [row for row in transitions if row["episode"] in val_eps],
        [row for row in transitions if row["episode"] in test_eps],
    )


def _design(rows, names):
    columns = [
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ]
    columns.append(np.asarray([row["action"] for row in rows], dtype=float))
    return np.column_stack(columns)


def _fit(train, names):
    X = _design(train, names)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights, float(np.mean(np.var(Y, axis=0)))


def _evaluate(train, eval_rows, names):
    mean_x, mean_y, weights, train_var = _fit(train, names)
    X = _design(eval_rows, names)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in eval_rows])
    pred = (X - mean_x) @ weights + mean_y
    residual = Y - pred
    per_dim = np.mean(residual ** 2, axis=0) / (np.var(Y, axis=0) + 1e-8)
    return float(np.mean(per_dim)), residual


def _leakage(train, eval_rows, names, residual, width):
    omitted = [
        name for name in _feature_names(width) if name not in names
    ]
    score = residual.mean(axis=1)
    leaks = []
    for name in omitted:
        values = np.asarray([row["features"][name] for row in eval_rows], dtype=float)
        if np.std(values) < 1e-8:
            continue
        corr = float(np.corrcoef(score, values)[0, 1])
        if np.isfinite(corr):
            leaks.append((abs(corr), name, corr))
    leaks.sort(reverse=True)
    return leaks[:5]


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

    selected = []
    path = []
    baseline, _ = _evaluate(train, val, selected)
    current = baseline
    print("step=0 dim=%d val_nmse=%.4f" % (len(selected), current), flush=True)
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            nmse, _ = _evaluate(train, val, selected + [name])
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
        print(
            "step=%d dim=%d added=%s val_nmse=%.4f"
            % (len(selected), len(selected), best_name, best_nmse),
            flush=True,
        )

    train_val = train + val
    test_nmse, residual = _evaluate(train_val, test, selected)
    full_test_nmse, _ = _evaluate(train_val, test, names)
    prefix_test = []
    for count in range(1, len(selected) + 1):
        nmse, _ = _evaluate(train_val, test, selected[:count])
        prefix_test.append({
            "dim": count,
            "feature": selected[count - 1],
            "test_nmse": float(nmse),
        })
    print("prefix_test=" + json.dumps(prefix_test), flush=True)
    test_leakage = _leakage(train_val, test, selected, residual, width)
    print(
        "selected_dim=%d selected=%s"
        % (len(selected), selected),
        flush=True,
    )
    print(
        "test_nmse=%.4f full_bank_test_nmse=%.4f"
        % (test_nmse, full_test_nmse),
        flush=True,
    )
    print("leakage=%s" % json.dumps(test_leakage), flush=True)

    shuffled = []
    for row in train:
        item = dict(row)
        item["next"] = row["next"].copy()
        shuffled.append(item)
    targets = [row["next"] for row in train]
    rng = np.random.RandomState(12345)
    rng.shuffle(targets)
    for item, value in zip(shuffled, targets):
        item["next"] = value
    control_nmse, _ = _evaluate(shuffled, test, selected)
    print("shuffled_target_test_nmse=%.4f" % control_nmse, flush=True)

    report = {
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "bank": names,
        "selected": selected,
        "selected_dim": len(selected),
        "path": path,
        "prefix_test": prefix_test,
        "baseline_val_nmse": baseline,
        "test_nmse": test_nmse,
        "full_bank_test_nmse": full_test_nmse,
        "leakage": test_leakage,
        "shuffled_target_test_nmse": control_nmse,
    }
    out = ROOT / "results" / "highlevel_feature_selection.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
