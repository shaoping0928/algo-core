"""Compare self-supervised value/risk on raw states versus compressed states."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import (
    ContextualPredictiveState,
    ContextualPredictiveStateConfig,
    OutcomeHead,
    OutcomeHeadConfig,
    PredictiveStateConfig,
    return_to_go,
    terminal_within,
)
from core.arch.outcome_head import risk_report, value_report
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_highlevel_transition import _collect_bridge

HORIZONS = (1, 5, 10, 20)


def _collect_env(env_class, action_count, episodes=240, cap=80, seed=0, **kwargs):
    lag = int(kwargs.get("lag", 0))
    extra = {key: value for key, value in kwargs.items() if key != "lag"}
    states = []
    actions = []
    feedback = []
    terminal = []
    episode_ids = []
    for episode in range(episodes):
        env = env_class(seed=seed + episode, lag=lag, cap=cap, **extra)
        obs = env.reset()
        rng = np.random.RandomState(seed + episode)
        for _step in range(cap):
            action = int(rng.randint(action_count))
            states.append(np.asarray(obs, dtype=float))
            actions.append(action)
            episode_ids.append(episode)
            obs, dopamine, done = env.step(action)
            feedback.append(float(dopamine))
            terminal.append(1.0 if done else 0.0)
            if done:
                break
    return (
        np.vstack(states),
        np.asarray(actions),
        np.asarray(feedback),
        np.asarray(terminal),
        np.asarray(episode_ids),
    )


def _split(episodes, seed=0):
    unique = sorted({int(item) for item in episodes})
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    train_cut = int(0.6 * len(unique))
    test_cut = int(0.8 * len(unique))
    return set(unique[:train_cut]), set(unique[test_cut:])


def _value_risk(
    states, feedback, terminal, episodes, train_eps, test_eps,
    feature_mode="linear",
):
    train = np.isin(episodes, list(train_eps))
    test = np.isin(episodes, list(test_eps))
    head = OutcomeHead(OutcomeHeadConfig(
        gamma=0.99, risk_horizons=HORIZONS, logistic_steps=30,
        feature_mode=feature_mode,
    )).fit(
        states[train], feedback[train], episodes[train], terminal[train],
    )
    value_target = return_to_go(feedback[test], episodes[test], gamma=0.99)
    value_stats = value_report(head.predict_value(states[test]), value_target)
    risk_stats = {}
    for horizon in HORIZONS:
        labels = terminal_within(terminal[test], episodes[test], horizon)
        if np.sum(labels) == 0:
            continue
        risk_stats[str(horizon)] = risk_report(
            head.predict_risk(states[test], horizon), labels,
        )
    return value_stats, risk_stats


def _run(name, states, actions, feedback, terminal, episodes):
    train_eps, test_eps = _split(episodes)
    train = np.isin(episodes, list(train_eps))
    raw_linear_value, raw_linear_risk = _value_risk(
        states, feedback, terminal, episodes, train_eps, test_eps, "linear",
    )
    raw_quad_value, raw_quad_risk = _value_risk(
        states, feedback, terminal, episodes, train_eps, test_eps, "quadratic",
    )
    compressor = ContextualPredictiveState(
        ContextualPredictiveStateConfig(
            predictive=PredictiveStateConfig(
                horizons=(1, 5, 10, 20),
                max_dim=10,
                val_fraction=0.2,
                seed=0,
            ),
            val_fraction=0.2,
            seed=0,
            try_events=False,
        ),
    ).fit(states[train], actions[train], episodes[train])
    latent = compressor.encode(states, actions, episodes)
    latent_linear_value, latent_linear_risk = _value_risk(
        latent, feedback, terminal, episodes, train_eps, test_eps, "linear",
    )
    latent_quad_value, latent_quad_risk = _value_risk(
        latent, feedback, terminal, episodes, train_eps, test_eps, "quadratic",
    )
    print(
        "%s selected_strides=%s selected_dim=%d"
        % (
            name, compressor.diagnostics()["chosen_strides"],
            compressor.diagnostics()["model"]["dim"],
        ),
        flush=True,
    )
    print(
        "  value raw_lin=%.4f raw_quad=%.4f latent_lin=%.4f latent_quad=%.4f mean=%.4f"
        % (
            raw_linear_value["nmse"], raw_quad_value["nmse"],
            latent_linear_value["nmse"], latent_quad_value["nmse"],
            raw_linear_value["mean_baseline_nmse"],
        ),
        flush=True,
    )
    for horizon in (1, 10, 20):
        key = str(horizon)
        if key not in raw_linear_risk:
            continue
        print(
            "  risk h=%s raw_lin=%.3f raw_quad=%.3f latent_lin=%.3f latent_quad=%.3f"
            % (
                horizon,
                raw_linear_risk[key]["auc"],
                raw_quad_risk[key]["auc"],
                latent_linear_risk[key]["auc"],
                latent_quad_risk[key]["auc"],
            ),
            flush=True,
        )
    return {
        "compressor": compressor.diagnostics(),
        "raw_linear": {
            "value": raw_linear_value, "risk": raw_linear_risk,
        },
        "raw_quadratic": {
            "value": raw_quad_value, "risk": raw_quad_risk,
        },
        "latent_linear": {
            "value": latent_linear_value, "risk": latent_linear_risk,
        },
        "latent_quadratic": {
            "value": latent_quad_value, "risk": latent_quad_risk,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=2)
    args = parser.parse_args()

    _bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    flappy_states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    flappy_actions = np.asarray([int(row.action) for row in replay])
    flappy_feedback = np.asarray([float(row.signal.dopamine) for row in replay])
    flappy_terminal = np.asarray([
        1.0 if (bool(row.signal.done) or float(row.signal.pain) > 0.5) else 0.0
        for row in replay
    ])
    flappy_episodes = np.asarray([int(row.episode) for row in replay])

    cartpole = _collect_env(DelayedCartPole, 2, episodes=240, cap=80, lag=0)
    delayed = _collect_env(DelayedCartPole, 2, episodes=240, cap=80, lag=2)
    partial = _collect_env(
        DelayedCartPole, 2, episodes=240, cap=80, lag=0, partial=True,
    )

    report = {
        "flappy": _run(
            "flappy", flappy_states, flappy_actions, flappy_feedback,
            flappy_terminal, flappy_episodes,
        ),
        "cartpole": _run("cartpole", *cartpole),
        "delayed_cartpole": _run("delayed_cartpole", *delayed),
        "partial_cartpole": _run("partial_cartpole", *partial),
    }
    out = ROOT / "results" / "state_outcome_cross_task.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
