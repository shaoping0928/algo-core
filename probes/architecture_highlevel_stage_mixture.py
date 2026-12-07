"""Mixture-of-experts over destination stages.

Each destination stage gets a continuous head; final prediction is the
classifier-probability-weighted mixture of those heads.  This avoids feeding
soft probabilities into a head trained on hard one-hot destinations.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_hybrid import (
    _basis,
    _continuous_global,
    _fit_ridge,
    _onehot,
    _predict,
)
from probes.architecture_highlevel_hybrid_heads import (
    MIN_HEAD_ROWS,
    _classifier_scores,
    _eval_with_heads,
    _fit_global,
    _fit_local,
    _softmax,
)
from probes.architecture_highlevel_shared_basis import _select_shared
from probes.architecture_highlevel_temporal_views import _names, _values
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _segments,
    _window_segments,
)


def _fit_heads(train, names, stages):
    global_model = _fit_global(train, names, stages)
    heads = {}
    for stage in stages:
        rows = [row for row in train if str(row["dst_stage"]) == stage]
        if len(rows) >= MIN_HEAD_ROWS:
            heads[stage] = _fit_local(rows, names, stages)
    return global_model, heads


def _predict_row(row, names, stages, model):
    X = np.column_stack([
        _basis([row], names),
        [[float(row["action"])]],
        _onehot([row], stages, "src_stage"),
    ])
    return _predict(model, X)[0]


def _mixture(train, test, names, stages, probabilities, temperature=1.0):
    global_model, heads = _fit_heads(train, names, stages)
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / float(temperature)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    predictions = []
    for row_idx, row in enumerate(test):
        local = []
        for stage in stages:
            model = heads.get(stage, global_model)
            local.append(_predict_row(row, names, stages, model))
        local = np.vstack(local)
        predictions.append(weights[row_idx] @ local)
    pred = np.vstack(predictions)
    actual = np.vstack([np.asarray(row["next"], dtype=float) for row in test])
    train_y = np.vstack([np.asarray(row["next"], dtype=float) for row in train])
    var = np.var(train_y, axis=0) + 1e-8
    per_dim = np.mean((pred - actual) ** 2, axis=0) / var
    return {
        "nmse": float(np.mean(per_dim)),
        "per_dim": [float(item) for item in per_dim],
        "heads": sorted(heads),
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
    names, _path = _select_shared(train, val, _names(width))
    stages = sorted(
        {str(row["src_stage"]) for row in train}
        | {str(row["dst_stage"]) for row in train}
    )
    scores, actual = _classifier_scores(train, test, names, stages)
    predicted = np.argmax(scores, axis=1)
    probabilities = _softmax(scores)
    print(
        "transitions=%d train=%d val=%d test=%d basis=%d stages=%s accuracy=%.3f"
        % (
            len(transitions), len(train), len(val), len(test), len(names),
            stages, float(np.mean(predicted == actual)),
        ),
        flush=True,
    )
    global_nmse, global_dim = _continuous_global(
        train, test, names, stages,
    )
    hard = _eval_with_heads(
        train, test, names, stages, predicted, "dst_stage",
    )
    oracle = _eval_with_heads(
        train, test, names, stages, actual, "dst_stage",
    )
    print(
        "global=%.4f per_dim=%s"
        % (global_nmse, [round(item, 4) for item in global_dim]),
        flush=True,
    )
    print(
        "hard_head=%.4f per_dim=%s heads=%s"
        % (
            hard["nmse"], [round(item, 4) for item in hard["per_dim"]],
            hard["heads"],
        ),
        flush=True,
    )
    print(
        "oracle_head=%.4f per_dim=%s heads=%s"
        % (
            oracle["nmse"], [round(item, 4) for item in oracle["per_dim"]],
            oracle["heads"],
        ),
        flush=True,
    )
    reports = {
        "global": {"nmse": global_nmse, "per_dim": global_dim},
        "hard_head": hard,
        "oracle_head": oracle,
    }
    for temperature in (0.5, 1.0, 2.0):
        report = _mixture(
            train, test, names, stages, probabilities, temperature,
        )
        reports["mixture_t%.1f" % temperature] = report
        print(
            "mixture_t%.1f=%.4f per_dim=%s heads=%s"
            % (
                temperature, report["nmse"],
                [round(item, 4) for item in report["per_dim"]],
                report["heads"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "highlevel_stage_mixture.json"
    out.write_text(json.dumps({
        "segmentation": segmentation,
        "transitions": len(transitions),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "basis": names,
        "stages": stages,
        "stage_accuracy": float(np.mean(predicted == actual)),
        "reports": reports,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
