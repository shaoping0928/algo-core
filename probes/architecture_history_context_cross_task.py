"""Cross-task check for generic history/context augmentation.

Compares the Markov ``PredictiveState`` with the same component on
``HistoryContext``-augmented features for delayed-action and partially observed
streams.  No task-specific features are used: the adapter only sees numeric
states, numeric actions and episode ids.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import (
    ContextualPredictiveState,
    ContextualPredictiveStateConfig,
    HistoryContext,
    HistoryContextConfig,
    PredictiveState,
    PredictiveStateConfig,
)
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_highlevel_transition import _collect_bridge

HORIZONS = (1, 5, 10, 20)


def _collect_env(env_class, action_count, episodes=240, cap=100, seed=0, **kwargs):
    states = []
    actions = []
    episode_ids = []
    lag = int(kwargs.get("lag", 0))
    extra = {key: value for key, value in kwargs.items() if key != "lag"}
    for episode in range(episodes):
        env = env_class(
            seed=seed + episode, lag=lag, cap=cap, **extra,
        )
        obs = env.reset()
        rng = np.random.RandomState(seed + episode)
        for _step in range(cap):
            action = int(rng.randint(action_count))
            states.append(np.asarray(obs, dtype=float))
            actions.append(action)
            episode_ids.append(episode)
            obs, _dopamine, done = env.step(action)
            if done:
                break
    return np.vstack(states), np.asarray(actions), np.asarray(episode_ids)


def _split(episodes, seed=0):
    unique = sorted({int(item) for item in episodes})
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    train_cut = int(0.6 * len(unique))
    test_cut = int(0.8 * len(unique))
    return set(unique[:train_cut]), set(unique[test_cut:])


def _evaluate(model, states, actions, episodes, test_eps, raw_dim):
    grouped = defaultdict(list)
    for index, episode in enumerate(episodes):
        grouped[int(episode)].append(index)
    reports = {}
    for horizon in HORIZONS:
        errors = []
        actual = []
        for episode in sorted(test_eps):
            indices = np.asarray(grouped[episode], dtype=int)
            for position in range(len(indices) - horizon):
                start = indices[position]
                action_seq = [
                    int(actions[indices[position + offset]])
                    for offset in range(horizon)
                ]
                prediction = model.rollout(states[start], action_seq)
                errors.append(np.asarray(prediction)[:raw_dim])
                actual.append(states[indices[position + horizon]][:raw_dim])
        if not errors:
            reports[str(horizon)] = {"support": 0}
            continue
        errors = np.vstack(errors)
        actual = np.vstack(actual)
        variance = np.var(actual, axis=0) + 1e-8
        per_view = np.mean((errors - actual) ** 2, axis=0) / variance
        reports[str(horizon)] = {
            "support": int(len(errors)),
            "nmse": float(np.mean(per_view)),
            "per_view": [float(item) for item in per_view],
        }
    return reports


def _run(name, states, actions, episodes, mode="markov"):
    train_eps, test_eps = _split(episodes)
    train = np.isin(episodes, list(train_eps))
    raw_dim = int(states.shape[1])
    if mode == "auto":
        model = ContextualPredictiveState(
            ContextualPredictiveStateConfig(
                predictive=PredictiveStateConfig(
                    horizons=HORIZONS,
                    max_dim=10,
                    val_fraction=0.2,
                    seed=0,
                ),
                val_fraction=0.2,
                seed=0,
            ),
        ).fit(states[train], actions[train], episodes[train])
        features = model.transform(states, actions, episodes)
        evaluation = _evaluate(
            model, features, actions, episodes, test_eps, raw_dim,
        )
        diagnostics = model.diagnostics()
        print(
            "%s auto strides=%s dim=%d mode=%s features=%d"
            % (
                name, diagnostics["chosen_strides"],
                diagnostics["model"]["dim"], diagnostics["model"]["mode"],
                features.shape[1],
            ),
            flush=True,
        )
    else:
        if mode == "history":
            context = HistoryContext(HistoryContextConfig(
                strides=(1, 2, 3, 4), include_current=True,
            )).fit(states[train], actions[train, None], episodes[train])
            features = context.transform(states, actions[:, None], episodes)
        else:
            context = None
            features = states
        model = PredictiveState(PredictiveStateConfig(
            horizons=HORIZONS,
            max_dim=min(int(features.shape[1]), 10),
            val_fraction=0.2,
            seed=0,
        )).fit(features[train], actions[train], episodes[train])
        evaluation = _evaluate(
            model, features, actions, episodes, test_eps, raw_dim,
        )
        diagnostics = model.diagnostics()
        print(
            "%s mode=%s dim=%d selected=%s features=%d"
            % (
                name, mode, diagnostics["dim"], diagnostics["mode"],
                features.shape[1],
            ),
            flush=True,
        )
    for horizon in HORIZONS:
        item = evaluation[str(horizon)]
        if item["support"]:
            print(
                "  h=%d support=%d nmse=%.4f"
                % (horizon, item["support"], item["nmse"]),
                flush=True,
            )
    return {
        "mode": mode,
        "feature_dim": int(features.shape[1]),
        "diagnostics": diagnostics,
        "evaluation": evaluation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=2)
    args = parser.parse_args()

    _bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    flappy_states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    flappy_actions = np.asarray([int(row.action) for row in replay])
    flappy_episodes = np.asarray([int(row.episode) for row in replay])

    delayed = _collect_env(
        DelayedCartPole, 2, episodes=240, cap=80, lag=2,
    )
    partial = _collect_env(
        DelayedCartPole, 2, episodes=240, cap=80, lag=0, partial=True,
    )

    report = {
        "flappy_markov": _run(
            "flappy", flappy_states, flappy_actions, flappy_episodes, "markov",
        ),
        "flappy_history": _run(
            "flappy", flappy_states, flappy_actions, flappy_episodes, "history",
        ),
        "flappy_auto": _run(
            "flappy", flappy_states, flappy_actions, flappy_episodes, "auto",
        ),
        "delayed_cartpole_markov": _run(
            "delayed_cartpole", *delayed, "markov",
        ),
        "delayed_cartpole_history": _run(
            "delayed_cartpole", *delayed, "history",
        ),
        "delayed_cartpole_auto": _run(
            "delayed_cartpole", *delayed, "auto",
        ),
        "partial_cartpole_markov": _run(
            "partial_cartpole", *partial, "markov",
        ),
        "partial_cartpole_history": _run(
            "partial_cartpole", *partial, "history",
        ),
        "partial_cartpole_auto": _run(
            "partial_cartpole", *partial, "auto",
        ),
    }
    out = ROOT / "results" / "history_context_cross_task.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
