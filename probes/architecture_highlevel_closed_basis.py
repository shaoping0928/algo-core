"""Learn a closed high-level basis with a reconstruction penalty.

A basis must both predict the next low-level condensate and reconstruct the
full universal feature vector from the current basis.  The selected dimension
is again an outcome.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import (
    _design,
    _names,
    _values,
)
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)
from probes.architecture_highlevel_transition_eval import (
    _value_head,
    _value_map,
)

RIDGE = 1e-2
MIN_GAIN = 1e-4
RECON_WEIGHT = 0.5


def _state_matrix(rows, names):
    if not names:
        return np.zeros((len(rows), 0), dtype=float)
    return np.column_stack([
        np.asarray([row["features"][name] for row in rows], dtype=float)
        for name in names
    ])


def _fit_ridge(X, Y, alpha=RIDGE):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    if X.shape[1] == 0:
        return mean_x, mean_y, np.zeros((0, Y.shape[1]), dtype=float)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _predict(model, X):
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _transition(train, names):
    X = _design(train, names)
    if names:
        Y = np.column_stack([
            np.asarray(
                [row["next_features"][name] for row in train], dtype=float,
            )
            for name in names
        ])
    else:
        Y = np.zeros((len(train), 0), dtype=float)
    return _fit_ridge(X, Y)


def _decoder(train, target_names, basis_names, source="features"):
    if basis_names:
        X = np.column_stack([
            np.asarray([row[source][name] for row in train], dtype=float)
            for name in basis_names
        ])
    else:
        X = np.zeros((len(train), 0), dtype=float)
    Y = np.column_stack([
        np.asarray([row["next_features"][name] for row in train], dtype=float)
        for name in target_names
    ])
    return _fit_ridge(X, Y)


def _reconstruction(train, eval_rows, names):
    X = _state_matrix(train, names)
    Y = np.column_stack([
        np.asarray([row["features"][name] for row in train], dtype=float)
        for name in _ALL_NAMES
    ])
    model = _fit_ridge(X, Y)
    pred = _predict(model, _state_matrix(eval_rows, names))
    actual = np.column_stack([
        np.asarray([row["features"][name] for row in eval_rows], dtype=float)
        for name in _ALL_NAMES
    ])
    var = np.var(Y, axis=0) + 1e-8
    return float(np.mean(np.mean((pred - actual) ** 2, axis=0) / var))


def _one_step(train, eval_rows, names, target_names):
    transition = _transition(train, names)
    decoder = _decoder(
        train, target_names, names, source="next_features",
    )
    X = _design(eval_rows, names)
    basis_next = _predict(transition, X)
    pred = _predict(decoder, basis_next)
    actual = np.column_stack([
        np.asarray([row["next"][dim] for row in eval_rows], dtype=float)
        for dim in range(len(target_names))
    ])
    var = np.var(
        np.column_stack([
            np.asarray([row["next"][dim] for row in train], dtype=float)
            for dim in range(len(target_names))
        ]), axis=0,
    ) + 1e-8
    residual = pred - actual
    per_dim = np.mean(residual ** 2, axis=0) / var
    return float(np.mean(per_dim)), per_dim, residual


def _rollout(train, test, names, width):
    transition = _transition(train, names)
    means = ["mean_%d" % dim for dim in range(width)]
    decoder = _decoder(train, means, names, source="next_features")
    actual_means = np.column_stack([
        np.asarray([row["next"][dim] for row in train], dtype=float)
        for dim in range(width)
    ])
    var = np.var(actual_means, axis=0) + 1e-8
    grouped = {}
    for row in test:
        grouped.setdefault(int(row["episode"]), []).append(row)
    errors = []
    for items in grouped.values():
        items = sorted(items, key=lambda row: int(row["start_step"]))
        if len(items) < 3:
            continue
        state = _state_matrix(items[:1], names)
        for step in range(1, 3):
            action = float(items[step - 1]["action"])
            X = np.concatenate([state, [[action]]], axis=1)
            state = _predict(transition, X)
            pred = _predict(decoder, state)
            actual = np.asarray([items[step - 1]["next"]], dtype=float)
            errors.append((pred - actual) ** 2 / var)
    if not errors:
        return None
    return float(np.mean(np.concatenate(errors)))


def _score(train, val, names, target_names):
    one, _, _ = _one_step(train, val, names, target_names)
    recon = _reconstruction(train, val, names)
    return float(one + RECON_WEIGHT * recon), float(one), float(recon)


def _select_closed(train, val, names, target_names):
    selected = []
    current, _, _ = _score(train, val, selected, target_names)
    path = []
    while True:
        remaining = [name for name in names if name not in selected]
        if not remaining:
            break
        scores = []
        for name in remaining:
            score, one, recon = _score(train, val, selected + [name], target_names)
            scores.append((score, name, one, recon))
        scores.sort()
        best, best_name, one, recon = scores[0]
        if best >= current - MIN_GAIN:
            break
        selected.append(best_name)
        current = best
        path.append({
            "dim": len(selected), "added": best_name,
            "score": float(best), "one_step": float(one),
            "reconstruction": float(recon),
        })
    return selected, path


def main():
    global _ALL_NAMES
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
    _ALL_NAMES = _names(width)
    target_names = ["mean_%d" % dim for dim in range(width)]

    shared, _shared_path = _select_shared(train, val, _ALL_NAMES)
    closed, closed_path = _select_closed(
        train, val, _ALL_NAMES, target_names,
    )
    print(
        "transitions=%d segmentation=%s train=%d val=%d test=%d bank=%d"
        % (
            len(transitions), segmentation, len(train), len(val), len(test),
            len(_ALL_NAMES),
        ),
        flush=True,
    )
    print("closed=%s" % closed, flush=True)
    print("closed_path=%s" % json.dumps(closed_path), flush=True)

    variants = {
        "shared": shared,
        "closed": closed,
        "full": _ALL_NAMES,
    }
    reports = {}
    for label, basis in variants.items():
        one, per_dim, _residual = _one_step(
            train_val, test, basis, target_names,
        )
        recon = _reconstruction(train_val, test, basis)
        rollout = _rollout(train_val, test, basis, width)
        value = _value_head(train_val, test, basis, value_map)
        reports[label] = {
            "dim": len(basis),
            "basis": basis,
            "one_step": float(one),
            "per_view": [float(item) for item in per_dim],
            "reconstruction": float(recon),
            "rollout2": None if rollout is None else float(rollout),
            "value": value,
        }
        print(
            "%s dim=%d one=%.4f recon=%.4f rollout2=%s value=%s"
            % (
                label, len(basis), one, recon,
                None if rollout is None else "%.4f" % rollout,
                None if value is None else "%.4f" % value["nmse"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_closed_basis.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "closed_path": closed_path,
        "variants": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
