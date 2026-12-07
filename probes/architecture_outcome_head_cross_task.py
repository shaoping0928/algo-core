"""Cross-task smoke test for the self-supervised value/risk heads.

Targets are generated only from stream feedback and observed terminal flags:
return-to-go is a discounted sum of feedback, and risk is whether a terminal
flag occurs within a horizon.  No human labels or task rewards are injected.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import (
    OutcomeHead,
    OutcomeHeadConfig,
    return_to_go,
    terminal_within,
)
from core.arch.outcome_head import risk_report, value_report
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.mountaincar_env import DelayedMountainCar
from probes.architecture_highlevel_transition import _collect_bridge

HORIZONS = (1, 5, 10, 20)


def _collect_env(env_class, action_count, episodes=240, cap=100, seed=0, **kwargs):
    lag = int(kwargs.get("lag", 0))
    extra = {key: value for key, value in kwargs.items() if key != "lag"}
    states = []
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
            episode_ids.append(episode)
            obs, dopamine, done = env.step(action)
            feedback.append(float(dopamine))
            terminal.append(1.0 if done else 0.0)
            if done:
                break
    return (
        np.vstack(states),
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


def _run(name, states, feedback, terminal, episodes):
    train_eps, test_eps = _split(episodes)
    train = np.isin(episodes, list(train_eps))
    test = np.isin(episodes, list(test_eps))
    head = OutcomeHead(OutcomeHeadConfig(
        gamma=0.99, risk_horizons=HORIZONS, logistic_steps=30,
    )).fit(
        states[train], feedback[train], episodes[train], terminal[train],
    )
    value_target = return_to_go(feedback[test], episodes[test], gamma=0.99)
    value = head.predict_value(states[test])
    value_stats = value_report(value, value_target)
    risk_stats = {}
    for horizon in HORIZONS:
        labels = terminal_within(terminal[test], episodes[test], horizon)
        if np.sum(labels) == 0:
            continue
        risk_stats[str(horizon)] = risk_report(
            head.predict_risk(states[test], horizon), labels,
        )
    print(
        "%s states=%d episodes=%d feedback=%.3f terminal=%.3f"
        % (
            name, states.shape[1], len(np.unique(episodes)),
            float(np.mean(feedback)), float(np.mean(terminal)),
        ),
        flush=True,
    )
    print(
        "  value nmse=%.4f baseline=%.4f corr=%.3f"
        % (
            value_stats["nmse"], value_stats["mean_baseline_nmse"],
            float(np.mean(value_stats["correlation"])),
        ),
        flush=True,
    )
    for horizon, stats in risk_stats.items():
        print(
            "  risk h=%s pos=%.3f auc=%s brier=%s"
            % (
                horizon, stats["positive_rate"],
                None if stats["auc"] is None else round(stats["auc"], 3),
                None if stats["brier"] is None else round(stats["brier"], 3),
            ),
            flush=True,
        )
    return {
        "states": int(states.shape[1]),
        "episodes": int(len(np.unique(episodes))),
        "train_episodes": len(train_eps),
        "test_episodes": len(test_eps),
        "diagnostics": head.diagnostics(),
        "value": value_stats,
        "risk": risk_stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cut-gap", type=int, default=2)
    args = parser.parse_args()

    _bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    flappy_states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    flappy_feedback = np.asarray([float(row.signal.dopamine) for row in replay])
    flappy_terminal = np.asarray([
        1.0 if (bool(row.signal.done) or float(row.signal.pain) > 0.5) else 0.0
        for row in replay
    ])
    flappy_episodes = np.asarray([int(row.episode) for row in replay])

    cartpole = _collect_env(DelayedCartPole, 2, episodes=240, cap=80, lag=0)
    mountaincar = _collect_env(
        DelayedMountainCar, 3, episodes=240, cap=100, lag=0,
    )

    report = {
        "flappy": _run(
            "flappy", flappy_states, flappy_feedback, flappy_terminal,
            flappy_episodes,
        ),
        "cartpole": _run("cartpole", *cartpole),
        "mountaincar": _run("mountaincar", *mountaincar),
    }
    out = ROOT / "results" / "outcome_head_cross_task.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
