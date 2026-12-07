"""Source-stage heads with multi-step basis rollout."""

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
)
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)

RIDGE = 1e-2


def _design(rows, names, stages, use_source=True):
    parts = [
        _basis(rows, names),
        np.asarray([[row["action"]] for row in rows], dtype=float),
    ]
    if use_source:
        parts.append(_onehot(rows, stages, "src_stage"))
    return np.column_stack(parts)


def _next_basis(rows, names):
    return np.column_stack([
        np.asarray([row["next_features"][name] for row in rows], dtype=float)
        for name in names
    ])


def _fit_global(train, names, stages, use_source):
    X = _design(train, names, stages, use_source)
    Y = _next_basis(train, names)
    return _fit_ridge(X, Y)


def _fit_source_heads(train, names, stages):
    global_model = _fit_global(train, names, stages, True)
    heads = {}
    for stage in stages:
        rows = [row for row in train if str(row["src_stage"]) == stage]
        if len(rows) >= MIN_HEAD_ROWS:
            heads[stage] = _fit_global(rows, names, stages, True)
    return global_model, heads


def _decoder(train, names):
    X = _next_basis(train, names)
    Y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    return _fit_ridge(X, Y)


def _decode(decoder, next_basis):
    return _predict(decoder, next_basis)


def _one_step(train, test, names, stages, use_source_heads):
    global_model, heads = (
        _fit_source_heads(train, names, stages)
        if use_source_heads else (_fit_global(train, names, stages, False), {})
    )
    decoder = _decoder(train, names)
    predictions = []
    for row in test:
        model = heads.get(str(row["src_stage"]), global_model)
        X = _design([row], names, stages, use_source_heads)
        predictions.append(_decode(decoder, _predict(model, X)))
    pred = np.vstack(predictions)
    actual = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    train_y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    var = np.var(train_y, axis=0) + 1e-8
    per_dim = np.mean((pred - actual) ** 2, axis=0) / var
    return float(np.mean(per_dim)), [float(item) for item in per_dim]


def _rollout(train, test, names, stages, use_source_heads, mode):
    global_model, heads = (
        _fit_source_heads(train, names, stages)
        if use_source_heads else (_fit_global(train, names, stages, False), {})
    )
    decoder = _decoder(train, names)
    scores, _actual = _classifier_scores(train, test, names, stages)
    predicted = np.argmax(scores, axis=1)
    test_index = {(int(row["episode"]), int(row["start_step"])): idx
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
        state = _basis(items[:1], names)
        source = str(items[0]["src_stage"])
        for step in range(2):
            row = items[step]
            model = heads.get(source, global_model) if use_source_heads else global_model
            source_vec = (
                np.eye(len(stages), dtype=float)[stages.index(source)]
                if use_source_heads else np.zeros((0,), dtype=float)
            )
            X = np.column_stack([
                state,
                [[float(row["action"])]],
                source_vec[None, :],
            ])
            state = _predict(model, X)
            pred = _decode(decoder, state)
            actual = np.asarray([row["next"]], dtype=float)
            errors.append((pred - actual) ** 2 / var)
            if step + 1 >= len(items):
                break
            if mode == "teacher":
                source = str(items[step + 1]["src_stage"])
            else:
                idx = test_index[(int(row["episode"]), int(row["start_step"]))]
                source = stages[int(predicted[idx])]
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
    for label, use_heads in (("global", False), ("source", True)):
        one, one_dim = _one_step(
            train, test, names, stages, use_heads,
        )
        pred_roll, pred_dim = _rollout(
            train, test, names, stages, use_heads, "predicted",
        )
        teacher_roll, teacher_dim = _rollout(
            train, test, names, stages, use_heads, "teacher",
        )
        reports[label] = {
            "one_step": one,
            "one_step_per_dim": one_dim,
            "rollout_predicted": pred_roll,
            "rollout_predicted_per_dim": pred_dim,
            "rollout_teacher": teacher_roll,
            "rollout_teacher_per_dim": teacher_dim,
        }
        print(
            "%s one=%.4f new_metric=%.4f" % (label, one, one),
            flush=True,
        )
        print(
            "%s rollout_pred=%.4f per_dim=%s"
            % (
                label, pred_roll,
                None if pred_dim is None else [round(item, 4) for item in pred_dim],
            ),
            flush=True,
        )
        print(
            "%s rollout_teacher=%.4f per_dim=%s"
            % (
                label, teacher_roll,
                None if teacher_dim is None else [round(item, 4) for item in teacher_dim],
            ),
            flush=True,
        )
    suffix = (
        "" if int(args.min_cut_gap) <= 1
        else "_gap%d" % int(args.min_cut_gap)
    )
    out = ROOT / "results" / ("highlevel_source_rollout%s.json" % suffix)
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
