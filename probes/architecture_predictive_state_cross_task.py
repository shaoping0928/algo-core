"""Cross-task smoke test for the generic predictive-state compressor.

The same component/config is applied to Flappy, CartPole, MountainCar and a
synthetic linear system.  No task-specific feature names or dimensions are
used; only the low-level observation stream, actions and episode ids.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import PredictiveState, PredictiveStateConfig
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.mountaincar_env import DelayedMountainCar
from probes.architecture_highlevel_transition import _collect_bridge

HORIZONS = (1, 5, 10, 20)


def _collect_env(env_class, action_count, episodes=200, cap=100, seed=0):
    states = []
    actions = []
    episode_ids = []
    for episode in range(episodes):
        env = env_class(seed=seed + episode, lag=0, cap=cap)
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
    return (
        np.vstack(states),
        np.asarray(actions),
        np.asarray(episode_ids),
    )


def _synthetic(seed=0, episodes=120, length=30, latent=3, obs=6, actions=2):
    rng = np.random.RandomState(seed)
    matrix = np.diag(rng.uniform(0.7, 0.95, size=latent))
    control = rng.normal(0.0, 0.2, size=(latent, actions))
    emission = rng.normal(0.0, 1.0, size=(obs, latent))
    states = []
    acts = []
    episode_ids = []
    for episode in range(episodes):
        state = rng.normal(0.0, 1.0, size=latent)
        for _step in range(length):
            states.append(emission @ state + 0.005 * rng.normal(size=obs))
            action = int(rng.randint(actions))
            acts.append(action)
            episode_ids.append(episode)
            state = (
                matrix @ state
                + control[:, action]
                + 0.005 * rng.normal(size=latent)
            )
    return np.vstack(states), np.asarray(acts), np.asarray(episode_ids)


def _split(episodes, seed=0):
    unique = sorted({int(item) for item in episodes})
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    train_cut = int(0.6 * len(unique))
    test_cut = int(0.8 * len(unique))
    return (
        set(unique[:train_cut]),
        set(unique[train_cut:test_cut]),
        set(unique[test_cut:]),
    )


def _evaluate(model, states, actions, episodes, test_eps):
    grouped = defaultdict(list)
    for index, episode in enumerate(episodes):
        grouped[int(episode)].append(index)
    reports = {}
    for horizon in HORIZONS:
        predictions = []
        actual = []
        starts = []
        for episode in sorted(test_eps):
            indices = np.asarray(grouped[episode], dtype=int)
            for position in range(len(indices) - horizon):
                start = indices[position]
                target = indices[position + horizon]
                action_seq = [
                    int(actions[indices[position + offset]])
                    for offset in range(horizon)
                ]
                predictions.append(model.rollout(states[start], action_seq))
                actual.append(states[target])
                starts.append(states[start])
        if not predictions:
            reports[str(horizon)] = {"support": 0}
            continue
        predictions = np.vstack(predictions)
        actual = np.vstack(actual)
        starts = np.vstack(starts)
        variance = np.var(actual, axis=0) + 1e-8
        model_per = np.mean((predictions - actual) ** 2, axis=0) / variance
        persistence_per = np.mean((starts - actual) ** 2, axis=0) / variance
        reports[str(horizon)] = {
            "support": int(len(predictions)),
            "model_nmse": float(np.mean(model_per)),
            "persistence_nmse": float(np.mean(persistence_per)),
            "per_view": [float(item) for item in model_per],
        }
    return reports


def _run(name, states, actions, episodes):
    train_eps, val_eps, test_eps = _split(episodes)
    train = np.isin(episodes, list(train_eps))
    model = PredictiveState(PredictiveStateConfig(
        horizons=HORIZONS,
        max_dim=min(int(states.shape[1]), 8),
        val_fraction=0.2,
        seed=0,
    )).fit(states[train], actions[train], episodes[train])
    diagnostics = model.diagnostics()
    evaluation = _evaluate(model, states, actions, episodes, test_eps)
    print(
        "%s dim=%d mode=%s obs=%d actions=%d train/test episodes=%d/%d"
        % (
            name, diagnostics["dim"], diagnostics["mode"], states.shape[1],
            len(np.unique(actions)), len(train_eps), len(test_eps),
        ),
        flush=True,
    )
    for horizon in HORIZONS:
        item = evaluation[str(horizon)]
        if not item["support"]:
            continue
        print(
            "  h=%d support=%d model=%.4f persistence=%.4f"
            % (
                horizon, item["support"], item["model_nmse"],
                item["persistence_nmse"],
            ),
            flush=True,
        )
    return {
        "states": int(states.shape[1]),
        "observations": int(len(states)),
        "episodes": int(len(np.unique(episodes))),
        "train_episodes": len(train_eps),
        "test_episodes": len(test_eps),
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

    cartpole = _collect_env(DelayedCartPole, 2, episodes=240, cap=100)
    mountaincar = _collect_env(DelayedMountainCar, 3, episodes=240, cap=100)
    synthetic = _synthetic()

    report = {
        "min_cut_gap": int(args.min_cut_gap),
        "synthetic": _run("synthetic", *synthetic),
        "flappy": _run(
            "flappy", flappy_states, flappy_actions, flappy_episodes,
        ),
        "cartpole": _run("cartpole", *cartpole),
        "mountaincar": _run("mountaincar", *mountaincar),
    }
    out = ROOT / "results" / "predictive_state_cross_task.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
