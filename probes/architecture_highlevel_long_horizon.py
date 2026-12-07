"""Macro long-horizon diagnostics for the hierarchical transition model.

The one-step / two-step probes hide a more basic question: how much long-horizon
data is actually available, and how does prediction error grow with horizon?
This probe reports:

1. transition-chain support per episode and per horizon;
2. fixed-horizon accuracy (persistence, mean, direct h-step ridge, iterative
   rollout);
3. whole-episode endpoint prediction from every intermediate stage;
4. displacement / direction metrics, not only absolute state MSE.

All models use the raw 6D stage means.  Splits are by episode.  The probe is
read-only and uses the admitted StageBridge cuts.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_transition import _collect_bridge, _segments

RIDGE = 1e-2
N_SPLITS = 10
HORIZONS = (1, 2, 3, 4)
EPS = 1e-9


def _design(rows, stages, extra=None):
    columns = [np.vstack([row["state"] for row in rows])]
    columns.append(np.asarray([[row["action"]] for row in rows], dtype=float))
    if extra is not None:
        columns.append(np.asarray(extra, dtype=float).reshape(-1, 1))
    onehot = np.zeros((len(rows), len(stages)), dtype=float)
    index = {label: pos for pos, label in enumerate(stages)}
    for pos, row in enumerate(rows):
        col = index.get(str(row["src_stage"]))
        if col is not None:
            onehot[pos, col] = 1.0
    columns.append(onehot)
    return np.column_stack(columns)


def _fit(X, Y):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + RIDGE * np.eye(X.shape[1])
    return mean_x, mean_y, np.linalg.solve(gram, Xc.T @ Yc)


def _predict(model, X):
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _episode_sequences(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row["episode"])].append(row)
    sequences = {}
    for ep, items in grouped.items():
        items.sort(key=lambda row: int(row["start_step"]))
        states = [np.asarray(items[0]["state"], dtype=float)]
        states.extend(np.asarray(row["next"], dtype=float) for row in items)
        sequences[int(ep)] = {
            "items": items,
            "states": np.vstack(states),
        }
    return sequences


def _samples(sequences, horizon):
    samples = []
    for ep, data in sequences.items():
        items = data["items"]
        states = data["states"]
        for start in range(len(states) - horizon):
            end = start + horizon
            actions = [
                items[start + offset]["action"] for offset in range(horizon)
            ]
            samples.append({
                "episode": int(ep),
                "start": int(start),
                "horizon": int(horizon),
                "state": states[start],
                "target": states[end],
                "delta": states[end] - states[start],
                "action": float(np.mean(actions)),
                "actions": actions,
                "src_stage": str(items[start]["src_stage"]),
            })
    return samples


def _metrics(prediction, samples, train_target, train_delta):
    start = np.vstack([sample["state"] for sample in samples])
    actual = np.vstack([sample["target"] for sample in samples])
    pred_delta = prediction - start
    actual_delta = actual - start
    target_var = np.var(train_target, axis=0) + EPS
    delta_var = np.var(train_delta, axis=0) + EPS
    per_view = np.mean((prediction - actual) ** 2, axis=0) / target_var
    per_view_delta = np.mean(
        (pred_delta - actual_delta) ** 2, axis=0,
    ) / delta_var
    cosine = []
    for left, right in zip(pred_delta, actual_delta):
        left_norm = float(np.linalg.norm(left))
        right_norm = float(np.linalg.norm(right))
        if right_norm > EPS and left_norm > EPS:
            cosine.append(float(np.dot(left, right) / (left_norm * right_norm)))
    sign = []
    correlation = []
    for dim in range(actual_delta.shape[1]):
        mask = np.abs(actual_delta[:, dim]) > EPS
        if np.any(mask):
            sign.append(float(np.mean(
                np.sign(pred_delta[mask, dim])
                == np.sign(actual_delta[mask, dim])
            )))
        if (
            np.std(pred_delta[:, dim]) > EPS
            and np.std(actual_delta[:, dim]) > EPS
        ):
            correlation.append(float(np.corrcoef(
                pred_delta[:, dim], actual_delta[:, dim],
            )[0, 1]))
    norm_ratio = []
    for left, right in zip(pred_delta, actual_delta):
        right_norm = float(np.linalg.norm(right))
        if right_norm > EPS:
            norm_ratio.append(float(np.linalg.norm(left) / right_norm))
    return {
        "n": int(len(samples)),
        "nmse": float(np.mean(per_view)),
        "nmse_delta": float(np.mean(per_view_delta)),
        "per_view": [float(item) for item in per_view],
        "per_view_delta": [float(item) for item in per_view_delta],
        "cosine": float(np.mean(cosine)) if cosine else None,
        "sign_accuracy": float(np.mean(sign)) if sign else None,
        "delta_corr": float(np.mean(correlation)) if correlation else None,
        "norm_ratio": float(np.mean(norm_ratio)) if norm_ratio else None,
    }


def _mean_optional(values):
    cleaned = [float(value) for value in values if value is not None]
    return float(np.mean(cleaned)) if cleaned else None


def _one_step_model(train_rows, stages):
    X = _design(train_rows, stages)
    Y = np.vstack([row["next"] for row in train_rows])
    return _fit(X, Y)


def _rollout(model, sample, items, horizon, stages):
    state = np.asarray(sample["state"], dtype=float)
    for offset in range(horizon):
        row = items[sample["start"] + offset]
        X = np.column_stack([
            state[None, :],
            [[float(row["action"])]],
            np.eye(len(stages), dtype=float)[
                stages.index(str(row["src_stage"]))
            ][None, :],
        ])
        state = _predict(model, X)[0]
    return state


def _fixed_horizon(sequences, splits, stages):
    reports = {}
    for horizon in HORIZONS:
        samples = _samples(sequences, horizon)
        rows = []
        for seed in range(N_SPLITS):
            train, val, test = _split(
                [row for data in sequences.values() for row in data["items"]],
                seed=seed,
            )
            train_eps = {int(row["episode"]) for row in train}
            test_eps = {int(row["episode"]) for row in test}
            fit_samples = [
                sample for sample in samples
                if sample["episode"] in train_eps
            ]
            eval_samples = [
                sample for sample in samples
                if sample["episode"] in test_eps
            ]
            if len(fit_samples) < 8 or not eval_samples:
                continue
            # One-step base model for iterative rollout.
            one_samples = _samples(sequences, 1)
            one_train = [
                sample for sample in one_samples
                if sample["episode"] in train_eps
            ]
            base_rows = [
                sequences[sample["episode"]]["items"][sample["start"]]
                for sample in one_train
            ]
            if len(base_rows) < 8:
                continue
            base_model = _one_step_model(base_rows, stages)

            train_target = np.vstack([s["target"] for s in fit_samples])
            train_delta = np.vstack([s["delta"] for s in fit_samples])
            X_train = _design(fit_samples, stages)
            Y_train = np.vstack([s["target"] for s in fit_samples])
            direct = _fit(X_train, Y_train)
            delta_model = _fit(X_train, train_delta)
            X_test = _design(eval_samples, stages)
            direct_pred = _predict(direct, X_test)
            delta_pred = _predict(delta_model, X_test) + np.vstack([
                s["state"] for s in eval_samples
            ])
            rollout_pred = np.vstack([
                _rollout(
                    base_model, sample,
                    sequences[sample["episode"]]["items"],
                    horizon, stages,
                )
                for sample in eval_samples
            ])
            persistence = np.vstack([s["state"] for s in eval_samples])
            mean_pred = np.repeat(
                np.mean(train_target, axis=0, keepdims=True),
                len(eval_samples), axis=0,
            )
            variants = {
                "persistence": persistence,
                "mean": mean_pred,
                "direct": direct_pred,
                "direct_delta": delta_pred,
                "rollout": rollout_pred,
            }
            for name, prediction in variants.items():
                rows.append((name, _metrics(
                    prediction, eval_samples, train_target, train_delta,
                )))
        summary = {}
        for name in (
            "persistence", "mean", "direct", "direct_delta", "rollout",
        ):
            items = [metrics for key, metrics in rows if key == name]
            if not items:
                continue
            summary[name] = {
                "nmse": float(np.mean([item["nmse"] for item in items])),
                "nmse_std": float(np.std([item["nmse"] for item in items])),
                "nmse_delta": float(np.mean([
                    item["nmse_delta"] for item in items
                ])),
                "nmse_delta_std": float(np.std([
                    item["nmse_delta"] for item in items
                ])),
                "per_view": [
                    float(item) for item in np.mean(
                        np.vstack([item["per_view"] for item in items]),
                        axis=0,
                    )
                ],
                "per_view_delta": [
                    float(item) for item in np.mean(
                        np.vstack([
                            item["per_view_delta"] for item in items
                        ]), axis=0,
                    )
                ],
                "cosine": _mean_optional([
                    item["cosine"] for item in items
                ]),
                "sign_accuracy": _mean_optional([
                    item["sign_accuracy"] for item in items
                ]),
                "delta_corr": _mean_optional([
                    item["delta_corr"] for item in items
                ]),
                "norm_ratio": _mean_optional([
                    item["norm_ratio"] for item in items
                ]),
                "splits": len(items),
            }
        test_counts = [
            len([
                sample for sample in samples
                if sample["episode"] in {
                    int(row["episode"]) for row in _split(
                        [
                            row for data in sequences.values()
                            for row in data["items"]
                        ], seed=seed,
                    )[2]
                }
            ])
            for seed in range(N_SPLITS)
        ]
        reports[str(horizon)] = {
            "support": len(samples),
            "test_support_mean": float(np.mean(test_counts)),
            "test_support_min": int(np.min(test_counts)),
            "test_support_max": int(np.max(test_counts)),
            "models": summary,
        }
    return reports


def _endpoint_samples(sequences):
    samples = []
    for ep, data in sequences.items():
        items = data["items"]
        states = data["states"]
        final = states[-1]
        for start in range(len(states) - 1):
            remaining = len(states) - 1 - start
            actions = [
                items[start + offset]["action"] for offset in range(remaining)
            ]
            samples.append({
                "episode": int(ep),
                "start": int(start),
                "remaining": int(remaining),
                "state": states[start],
                "target": final,
                "delta": final - states[start],
                "action": float(np.mean(actions)),
                "actions": actions,
                "src_stage": str(items[start]["src_stage"]),
            })
    return samples


def _endpoint_design(samples, stages):
    base = _design(samples, stages)
    remaining = np.asarray([[sample["remaining"]] for sample in samples])
    return np.column_stack([
        base[:, :7],
        np.log1p(remaining),
        remaining / 4.0,
        base[:, 7:],
    ])


def _endpoint(sequences, splits, stages):
    samples = _endpoint_samples(sequences)
    bins = {
        "r1": [s for s in samples if s["remaining"] == 1],
        "r2": [s for s in samples if s["remaining"] == 2],
        "r3plus": [s for s in samples if s["remaining"] >= 3],
        "all": samples,
    }
    rows = []
    for seed in range(N_SPLITS):
        all_rows = [
            row for data in sequences.values() for row in data["items"]
        ]
        train, val, test = _split(all_rows, seed=seed)
        train_eps = {int(row["episode"]) for row in train}
        test_eps = {int(row["episode"]) for row in test}
        fit_samples = [sample for sample in samples if sample["episode"] in train_eps]
        if len(fit_samples) < 8:
            continue
        train_target = np.vstack([s["target"] for s in fit_samples])
        train_delta = np.vstack([s["delta"] for s in fit_samples])
        X_train = _endpoint_design(fit_samples, stages)
        direct = _fit(X_train, train_target)
        delta_model = _fit(X_train, train_delta)
        one_samples = _samples(sequences, 1)
        one_train = [s for s in one_samples if s["episode"] in train_eps]
        base_rows = [
            sequences[s["episode"]]["items"][s["start"]]
            for s in one_train
        ]
        base_model = _one_step_model(base_rows, stages)
        for label, group in bins.items():
            eval_samples = [s for s in group if s["episode"] in test_eps]
            if not eval_samples:
                continue
            X_test = _endpoint_design(eval_samples, stages)
            direct_pred = _predict(direct, X_test)
            delta_pred = _predict(delta_model, X_test) + np.vstack([
                s["state"] for s in eval_samples
            ])
            rollout_pred = np.vstack([
                _rollout(
                    base_model, sample,
                    sequences[sample["episode"]]["items"],
                    sample["remaining"], stages,
                )
                for sample in eval_samples
            ])
            persistence = np.vstack([s["state"] for s in eval_samples])
            mean_pred = np.repeat(
                np.mean(train_target, axis=0, keepdims=True),
                len(eval_samples), axis=0,
            )
            for name, prediction in {
                "persistence": persistence,
                "mean": mean_pred,
                "direct": direct_pred,
                "direct_delta": delta_pred,
                "rollout": rollout_pred,
            }.items():
                rows.append((
                    label, name,
                    _metrics(prediction, eval_samples, train_target, train_delta),
                ))
    summary = {}
    for label in bins:
        summary[label] = {}
        for name in (
            "persistence", "mean", "direct", "direct_delta", "rollout",
        ):
            items = [
                metrics for key, model, metrics in rows
                if key == label and model == name
            ]
            if not items:
                continue
            summary[label][name] = {
                "nmse": float(np.mean([item["nmse"] for item in items])),
                "nmse_std": float(np.std([item["nmse"] for item in items])),
                "nmse_delta": float(np.mean([
                    item["nmse_delta"] for item in items
                ])),
                "nmse_delta_std": float(np.std([
                    item["nmse_delta"] for item in items
                ])),
                "cosine": _mean_optional([
                    item["cosine"] for item in items
                ]),
                "sign_accuracy": _mean_optional([
                    item["sign_accuracy"] for item in items
                ]),
                "norm_ratio": _mean_optional([
                    item["norm_ratio"] for item in items
                ]),
                "splits": len(items),
            }
    return {
        "support": {label: len(group) for label, group in bins.items()},
        "models": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=2)
    args = parser.parse_args()
    bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    rows = _segments(bridge, replay)
    sequences = _episode_sequences(rows)
    stages = sorted({str(row["src_stage"]) for row in rows})
    counts = Counter(len(data["items"]) for data in sequences.values())
    print(
        "gap=%d transitions=%d episodes=%d stages=%s"
        % (args.min_cut_gap, len(rows), len(sequences), stages),
        flush=True,
    )
    print("transitions_per_episode=%s" % dict(sorted(counts.items())), flush=True)
    for horizon in HORIZONS:
        support = len(_samples(sequences, horizon))
        print("horizon=%d support=%d" % (horizon, support), flush=True)

    fixed = _fixed_horizon(sequences, None, stages)
    print("\nfixed_horizon", flush=True)
    for horizon in HORIZONS:
        item = fixed[str(horizon)]
        print(
            "h=%d support=%d test_mean=%.1f"
            % (horizon, item["support"], item["test_support_mean"]),
            flush=True,
        )
        for name in (
            "persistence", "mean", "direct", "direct_delta", "rollout",
        ):
            if name not in item["models"]:
                continue
            model = item["models"][name]
            print(
                "  %s nmse=%.4f d=%.4f cos=%s sign=%s"
                % (
                    name, model["nmse"], model["nmse_delta"],
                    None if model["cosine"] is None else round(model["cosine"], 3),
                    None if model["sign_accuracy"] is None else round(model["sign_accuracy"], 3),
                ),
                flush=True,
            )

    endpoint = _endpoint(sequences, None, stages)
    print("\nendpoint", flush=True)
    print("support=%s" % endpoint["support"], flush=True)
    for label in ("r1", "r2", "r3plus", "all"):
        if label not in endpoint["models"]:
            continue
        print(label, flush=True)
        for name, model in endpoint["models"][label].items():
            print(
                "  %s nmse=%.4f d=%.4f cos=%s sign=%s"
                % (
                    name, model["nmse"], model["nmse_delta"],
                    None if model["cosine"] is None else round(model["cosine"], 3),
                    None if model["sign_accuracy"] is None else round(model["sign_accuracy"], 3),
                ),
                flush=True,
            )

    report = {
        "min_cut_gap": int(args.min_cut_gap),
        "transitions": len(rows),
        "episodes": len(sequences),
        "episode_transition_counts": {
            str(key): int(value) for key, value in sorted(counts.items())
        },
        "fixed_horizon": fixed,
        "endpoint": endpoint,
    }
    out = ROOT / "results" / "highlevel_long_horizon.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
