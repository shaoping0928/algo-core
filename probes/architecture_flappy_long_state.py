"""Audit what is actually learnable about Flappy long-horizon state.

The high-level stage probes compress a stage into a mean.  This probe asks the
complementary question at the low level: with the full 6D observation, how far
ahead can a learned linear model predict, which state components are needed, and
what does the learned stage layer contain?

Read-only.  Episode splits are by episode.  Teacher actions are used for the
horizon rollout, so this is a conditional-prediction audit, not a planner.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch.stage_bridge import StageBridge
from probes.architecture_highlevel_transition import _collect_bridge

RIDGE = 1e-2
HORIZONS = (1, 5, 10, 20, 40)
N_SPLITS = 10
EPS = 1e-8


def _group(replay):
    grouped = defaultdict(list)
    for row in replay:
        grouped[int(row.episode)].append(row)
    for items in grouped.values():
        items.sort(key=lambda row: int(row.step))
    return dict(sorted(grouped.items()))


def _split_episodes(grouped, seed, train_fraction=0.6):
    episodes = list(grouped)
    rng = np.random.RandomState(seed)
    rng.shuffle(episodes)
    cut = max(1, int(train_fraction * len(episodes)))
    return set(episodes[:cut]), set(episodes[cut:])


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


def _rollout(model, state, actions):
    state = np.asarray(state, dtype=float)
    for action in actions:
        X = np.concatenate([state, [float(action)], [1.0]])[None, :]
        state = _predict(model, X)[0]
    return state


def _one_step(samples, feature_index=None):
    rows = []
    for row in samples:
        obs = np.asarray(row.obs, dtype=float)
        nxt = np.asarray(row.next_obs, dtype=float)
        if feature_index is not None:
            obs = obs[feature_index]
            nxt = nxt[feature_index]
        rows.append((obs, int(row.action), nxt))
    X = np.column_stack([
        np.vstack([item[0] for item in rows]),
        np.asarray([[item[1]] for item in rows], dtype=float),
        np.ones((len(rows), 1)),
    ])
    Y = np.vstack([item[2] for item in rows])
    return _fit(X, Y), len(rows)


def _rollout_error(model, grouped, episode_set, horizon, feature_index=None):
    errors = []
    starts = []
    actuals = []
    for ep in sorted(episode_set):
        items = grouped[ep]
        for start in range(len(items) - horizon):
            actions = [items[start + offset].action for offset in range(horizon)]
            state = np.asarray(items[start].obs, dtype=float)
            if feature_index is not None:
                state = state[feature_index]
            prediction = _rollout(model, state, actions)
            actual = np.asarray(items[start + horizon].obs, dtype=float)
            if feature_index is not None:
                actual = actual[feature_index]
            errors.append(prediction)
            starts.append(np.asarray(items[start].obs, dtype=float)[feature_index]
                          if feature_index is not None
                          else np.asarray(items[start].obs, dtype=float))
            actuals.append(actual)
    if not errors:
        return None
    return np.vstack(errors), np.vstack(starts), np.vstack(actuals)


def _nmse(prediction, actual, train_target):
    var = np.var(train_target, axis=0) + EPS
    per_view = np.mean((prediction - actual) ** 2, axis=0) / var
    return float(np.mean(per_view)), [float(item) for item in per_view]


def _low_level_audit(grouped, seeds=range(N_SPLITS)):
    reports = {}
    for horizon in HORIZONS:
        rows = []
        support = []
        for seed in seeds:
            train_eps, test_eps = _split_episodes(grouped, seed)
            train_rows = [
                row for ep in train_eps for row in grouped[ep]
            ]
            model, _ = _one_step(train_rows)
            # Direct horizon model trained on the same training episodes.
            X_train = []
            Y_train = []
            for ep in train_eps:
                items = grouped[ep]
                for start in range(len(items) - horizon):
                    actions = [
                        items[start + offset].action
                        for offset in range(horizon)
                    ]
                    X_train.append(np.concatenate([
                        np.asarray(items[start].obs, dtype=float),
                        [float(np.mean(actions))],
                        [1.0],
                    ]))
                    Y_train.append(np.asarray(
                        items[start + horizon].obs, dtype=float,
                    ))
            direct = _fit(np.vstack(X_train), np.vstack(Y_train))
            train_target = np.vstack(Y_train)
            rollout = _rollout_error(model, grouped, test_eps, horizon)
            if rollout is None:
                continue
            prediction, starts, actual = rollout
            direct_pred = []
            for ep in sorted(test_eps):
                items = grouped[ep]
                for start in range(len(items) - horizon):
                    actions = [
                        items[start + offset].action
                        for offset in range(horizon)
                    ]
                    direct_pred.append(_predict(direct, np.concatenate([
                        np.asarray(items[start].obs, dtype=float),
                        [float(np.mean(actions))],
                        [1.0],
                    ])[None, :])[0])
            direct_pred = np.vstack(direct_pred)
            mean_pred = np.repeat(
                train_target.mean(axis=0, keepdims=True),
                len(actual), axis=0,
            )
            for name, value in (
                ("persistence", starts),
                ("mean", mean_pred),
                ("direct", direct_pred),
                ("rollout", prediction),
            ):
                overall, per_view = _nmse(value, actual, train_target)
                rows.append((name, overall, per_view))
            support.append(len(actual))
        summary = {}
        for name in ("persistence", "mean", "direct", "rollout"):
            values = [row for row in rows if row[0] == name]
            if not values:
                continue
            summary[name] = {
                "nmse": float(np.mean([item[1] for item in values])),
                "nmse_std": float(np.std([item[1] for item in values])),
                "per_view": [
                    float(item) for item in np.mean(
                        np.vstack([item[2] for item in values]), axis=0,
                    )
                ],
            }
        reports[str(horizon)] = {
            "support_total": int(sum(support)),
            "test_mean": float(np.mean(support)) if support else 0.0,
            "splits": len(support),
            "models": summary,
        }
    return reports


def _state_ablation(grouped, horizon=20, seed=0):
    train_eps, test_eps = _split_episodes(grouped, seed)
    train_rows = [row for ep in train_eps for row in grouped[ep]]
    full_model, _ = _one_step(train_rows)
    X_train = []
    Y_train = []
    for ep in train_eps:
        items = grouped[ep]
        for start in range(len(items) - horizon):
            actions = [
                items[start + offset].action for offset in range(horizon)
            ]
            X_train.append(np.concatenate([
                np.asarray(items[start].obs, dtype=float),
                [float(np.mean(actions))],
                [1.0],
            ]))
            Y_train.append(np.asarray(
                items[start + horizon].obs, dtype=float,
            ))
    X_train = np.vstack(X_train)
    Y_train = np.vstack(Y_train)
    full_direct = _fit(X_train, Y_train)
    full_pred = []
    actual = []
    for ep in sorted(test_eps):
        items = grouped[ep]
        for start in range(len(items) - horizon):
            actions = [
                items[start + offset].action for offset in range(horizon)
            ]
            full_pred.append(_predict(full_direct, np.concatenate([
                np.asarray(items[start].obs, dtype=float),
                [float(np.mean(actions))],
                [1.0],
            ])[None, :])[0])
            actual.append(np.asarray(items[start + horizon].obs, dtype=float))
    full_pred = np.vstack(full_pred)
    actual = np.vstack(actual)
    baseline, baseline_view = _nmse(full_pred, actual, Y_train)
    results = {
        "full": {
            "nmse": baseline,
            "per_view": baseline_view,
        },
        "drop": {},
    }
    for dim in range(6):
        keep = [index for index in range(6) if index != dim]
        X_sub = []
        for ep in train_eps:
            items = grouped[ep]
            for start in range(len(items) - horizon):
                actions = [
                    items[start + offset].action
                    for offset in range(horizon)
                ]
                X_sub.append(np.concatenate([
                    np.asarray(items[start].obs, dtype=float)[keep],
                    [float(np.mean(actions))],
                    [1.0],
                ]))
        model = _fit(np.vstack(X_sub), Y_train)
        predictions = []
        for ep in sorted(test_eps):
            items = grouped[ep]
            for start in range(len(items) - horizon):
                actions = [
                    items[start + offset].action
                    for offset in range(horizon)
                ]
                predictions.append(_predict(model, np.concatenate([
                    np.asarray(items[start].obs, dtype=float)[keep],
                    [float(np.mean(actions))],
                    [1.0],
                ])[None, :])[0])
        overall, per_view = _nmse(
            np.vstack(predictions), actual, Y_train,
        )
        results["drop"][str(dim)] = {
            "nmse": overall,
            "per_view": per_view,
        }
    return results


def _pca_compression(grouped, seeds=range(N_SPLITS)):
    reports = {}
    for dim in (2, 3, 4, 5, 6):
        rows = []
        for seed in seeds:
            train_eps, test_eps = _split_episodes(grouped, seed)
            train_obs = np.vstack([
                np.asarray(row.obs, dtype=float)
                for ep in sorted(train_eps) for row in grouped[ep]
            ])
            mean = train_obs.mean(axis=0)
            _u, _s, components = np.linalg.svd(
                train_obs - mean, full_matrices=False,
            )
            basis = components[:dim]
            X_train = []
            Y_train = []
            for ep in sorted(train_eps):
                for row in grouped[ep]:
                    latent = (np.asarray(row.obs, dtype=float) - mean) @ basis.T
                    next_latent = (
                        np.asarray(row.next_obs, dtype=float) - mean
                    ) @ basis.T
                    X_train.append(np.concatenate([
                        latent, [row.action], [1.0],
                    ]))
                    Y_train.append(next_latent)
            model = _fit(np.vstack(X_train), np.vstack(Y_train))
            for horizon in (1, 20, 40):
                predictions = []
                actual = []
                for ep in sorted(test_eps):
                    items = grouped[ep]
                    for start in range(len(items) - horizon):
                        latent = (
                            np.asarray(items[start].obs, dtype=float) - mean
                        ) @ basis.T
                        for step in range(horizon):
                            latent = _predict(model, np.concatenate([
                                latent,
                                [items[start + step].action],
                                [1.0],
                            ])[None, :])[0]
                        predictions.append(latent @ basis + mean)
                        actual.append(np.asarray(
                            items[start + horizon].obs, dtype=float,
                        ))
                predictions = np.vstack(predictions)
                actual = np.vstack(actual)
                var = np.var(actual, axis=0) + EPS
                per_view = np.mean(
                    (predictions - actual) ** 2, axis=0,
                ) / var
                rows.append((horizon, float(np.mean(per_view)), per_view))
        summary = {}
        for horizon in (1, 20, 40):
            items = [row for row in rows if row[0] == horizon]
            if not items:
                continue
            summary[str(horizon)] = {
                "nmse": float(np.mean([item[1] for item in items])),
                "nmse_std": float(np.std([item[1] for item in items])),
                "per_view": [
                    float(item) for item in np.mean(
                        np.vstack([item[2] for item in items]), axis=0,
                    )
                ],
            }
        reports[str(dim)] = summary
    return reports


def _impulse(model, start, steps=20):
    base = np.asarray(start, dtype=float)
    flap = np.asarray(start, dtype=float)
    output = []
    for step in range(steps):
        base = _rollout(model, base, [0])
        flap = _rollout(model, flap, [1] if step == 0 else [0])
        output.append([float(item) for item in flap - base])
    return output


def _stage_content(replay):
    bridge = StageBridge(min_separation=0.1, min_support=2, min_cut_gap=2)
    bridge.fit(replay)
    edges = []
    for source, items in sorted(bridge._stage_edges.items()):
        for edge in items:
            edges.append({
                "src": str(source),
                "dst": str(edge.dst_stage),
                "factor_id": int(edge.factor_id),
                "threshold": float(edge.threshold),
                "above": bool(edge.above),
                "mean_return": float(edge.mean_return),
                "success_prob": float(edge.success_prob),
                "support": int(edge.support),
            })
    return {
        "admitted": sorted(bridge.admitted),
        "cuts": len(bridge.cuts),
        "memory_segments": (
            len(bridge.memory.segments) if bridge.memory is not None else 0
        ),
        "stage_edges": edges,
        "stages": [
            {
                "stage_id": int(item.stage_id),
                "value": float(item.value),
                "support": int(item.support),
            }
            for item in bridge.belief.stages
        ],
        "factors": [
            {
                "stage_id": int(item.stage_id),
                "factor_id": int(item.factor_id),
                "support": int(item.support),
                "appeared": int(item.appeared),
                "stage_hits": int(item.stage_hits),
                "credit": float(item.credit),
            }
            for item in bridge.belief.factors
        ],
        "demand": (
            None if bridge.demand is None else {
                "stage_signal": str(bridge.demand.stage_signal),
                "factor_id": int(bridge.demand.factor_id),
                "threshold": float(bridge.demand.threshold),
                "above": bool(bridge.demand.above),
                "stage_value": float(bridge.demand.stage_value),
                "confidence": float(bridge.demand.confidence),
            }
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=2)
    args = parser.parse_args()
    _bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    grouped = _group(replay)
    print(
        "frames=%d episodes=%d" % (len(replay), len(grouped)),
        flush=True,
    )
    low = _low_level_audit(grouped)
    print("low_level", flush=True)
    for horizon in HORIZONS:
        item = low[str(horizon)]
        print(
            "h=%d support=%d test_mean=%.1f"
            % (horizon, item["support_total"], item["test_mean"]),
            flush=True,
        )
        for name in ("persistence", "mean", "direct", "rollout"):
            if name not in item["models"]:
                continue
            model = item["models"][name]
            print(
                "  %s nmse=%.6f per_view=%s"
                % (name, model["nmse"], np.round(model["per_view"], 5)),
                flush=True,
            )
    pca = _pca_compression(grouped)
    print("pca_compression", flush=True)
    for dim in (2, 3, 4, 5, 6):
        values = pca[str(dim)]
        print(
            "  dim=%d h1=%.6f h20=%.6f h40=%.6f"
            % (
                dim, values["1"]["nmse"], values["20"]["nmse"],
                values["40"]["nmse"],
            ),
            flush=True,
        )
    ablation = _state_ablation(grouped, horizon=20)
    print("ablation_h20 full=%s" % ablation["full"]["nmse"], flush=True)
    for dim in range(6):
        print(
            "  drop_%d nmse=%.6f delta=%.6f"
            % (
                dim, ablation["drop"][str(dim)]["nmse"],
                ablation["drop"][str(dim)]["nmse"] - ablation["full"]["nmse"],
            ),
            flush=True,
        )
    train_eps, test_eps = _split_episodes(grouped, 0)
    train_rows = [row for ep in train_eps for row in grouped[ep]]
    model, _ = _one_step(train_rows)
    start = np.mean(
        np.vstack([
            np.asarray(row.obs, dtype=float)
            for ep in test_eps for row in grouped[ep]
        ]), axis=0,
    )
    impulse = _impulse(model, start)
    print("impulse_start", np.round(start, 3).tolist(), flush=True)
    for step, delta in enumerate(impulse[:10], start=1):
        print("  step=%d delta=%s" % (step, np.round(delta, 4)), flush=True)
    stage = _stage_content(replay)
    print(
        "stage edges=%d stages=%d factors=%d"
        % (len(stage["stage_edges"]), len(stage["stages"]), len(stage["factors"])),
        flush=True,
    )
    for edge in stage["stage_edges"][:10]:
        print("  edge=%s" % edge, flush=True)
    report = {
        "min_cut_gap": int(args.min_cut_gap),
        "low_level": low,
        "pca_compression": pca,
        "state_ablation_h20": ablation,
        "action_impulse": impulse,
        "impulse_start": [float(item) for item in start],
        "stage_content": stage,
    }
    out = ROOT / "results" / "flappy_long_state.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
