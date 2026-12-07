"""Two-step rollout with top-k destination-stage hypotheses."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_hybrid import (
    _basis,
    _fit_ridge,
    _onehot,
    _predict,
)
from probes.architecture_highlevel_hybrid_heads import (
    MIN_HEAD_ROWS,
    _classifier_scores,
    _softmax,
)
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)


def _design(rows, names, stages):
    return np.column_stack([
        _basis(rows, names),
        np.asarray([[row["action"]] for row in rows], dtype=float),
        _onehot(rows, stages, "src_stage"),
    ])


def _next_basis(rows, names):
    return np.column_stack([
        np.asarray([row["next_features"][name] for row in rows], dtype=float)
        for name in names
    ])


def _fit(train, rows=None, names=None, stages=None):
    rows = train if rows is None else rows
    X = _design(rows, names, stages)
    Y = _next_basis(rows, names)
    return _fit_ridge(X, Y)


def _heads(train, names, stages):
    global_model = _fit(train, names=names, stages=stages)
    heads = {}
    for stage in stages:
        rows = [row for row in train if str(row["src_stage"]) == stage]
        if len(rows) >= MIN_HEAD_ROWS:
            heads[stage] = _fit(
                train, rows=rows, names=names, stages=stages,
            )
    return global_model, heads


def _decoder(train, names):
    X = _next_basis(train, names)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    return _fit_ridge(X, Y)


def _step(state, row, source, stages, global_model, heads):
    model = heads.get(source, global_model)
    X = np.column_stack([
        state,
        [[float(row["action"])]],
        np.eye(len(stages), dtype=float)[stages.index(source)][None, :],
    ])
    return _predict(model, X)


def _rollout(train, test, names, stages, mode):
    global_model, heads = _heads(train, names, stages)
    decoder = _decoder(train, names)
    scores, _actual = _classifier_scores(train, test, names, stages)
    probs = _softmax(scores)
    index = {(int(row["episode"]), int(row["start_step"])): idx
             for idx, row in enumerate(test)}
    grouped = {}
    for row in test:
        grouped.setdefault(int(row["episode"]), []).append(row)
    train_y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    var = np.var(train_y, axis=0) + 1e-8
    errors = []
    for items in grouped.values():
        items = sorted(items, key=lambda row: int(row["start_step"]))
        if len(items) < 3:
            continue
        row0, row1 = items[0], items[1]
        state = _basis([row0], names)
        state = _step(
            state, row0, str(row0["src_stage"]), stages,
            global_model, heads,
        )
        pred0 = _predict(decoder, state)
        errors.append((pred0 - np.asarray([row0["next"]])) ** 2 / var)
        idx = index[(int(row0["episode"]), int(row0["start_step"]))]
        if mode == "teacher":
            branches = [(1.0, str(row1["src_stage"]))]
        elif mode == "argmax":
            branches = [(1.0, stages[int(np.argmax(probs[idx]))])]
        else:
            count = int(mode)
            order = np.argsort(probs[idx])[::-1][:count]
            total = float(np.sum(probs[idx][order])) + 1e-12
            branches = [
                (float(probs[idx][stage_idx]) / total, stages[int(stage_idx)])
                for stage_idx in order
            ]
        pred1 = np.zeros((1, train_y.shape[1]), dtype=float)
        for weight, source in branches:
            next_state = _step(
                state, row1, source, stages, global_model, heads,
            )
            pred1 += weight * _predict(decoder, next_state)
        errors.append((pred1 - np.asarray([row1["next"]])) ** 2 / var)
    if not errors:
        return None, None
    stacked = np.vstack(errors)
    per_dim = np.mean(stacked, axis=0)
    return float(np.mean(per_dim)), [float(item) for item in per_dim]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=1)
    args = parser.parse_args()
    bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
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
        "transitions=%d train=%d val=%d test=%d basis=%d stages=%s"
        % (len(transitions), len(train), len(val), len(test), len(names), stages),
        flush=True,
    )
    reports = {}
    for mode in ("argmax", "2", "3", "teacher"):
        nmse, per_dim = _rollout(train, test, names, stages, mode)
        reports[mode] = {
            "nmse": nmse,
            "per_dim": per_dim,
        }
        print(
            "mode=%s nmse=%s per_dim=%s"
            % (
                mode, None if nmse is None else "%.4f" % nmse,
                None if per_dim is None else [round(item, 4) for item in per_dim],
            ),
            flush=True,
        )
    suffix = (
        "" if int(args.min_cut_gap) <= 1
        else "_gap%d" % int(args.min_cut_gap)
    )
    out = ROOT / "results" / ("highlevel_stage_beam_rollout%s.json" % suffix)
    out.write_text(json.dumps({
        "min_cut_gap": int(args.min_cut_gap),
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": names,
        "stages": stages,
        "reports": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
