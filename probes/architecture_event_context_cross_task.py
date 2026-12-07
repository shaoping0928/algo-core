"""Cross-task smoke test for generic event/context features.

Positive control: a switching linear system where the event channel identifies
the active dynamics.  Negative control: Flappy, where events are derived from
the same state and should not automatically help.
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
    EventContext,
    EventContextConfig,
    PredictiveState,
    PredictiveStateConfig,
)
from core.arch.stage_bridge import StageBridge
from probes.architecture_highlevel_transition import _collect_bridge

HORIZONS = (1, 5, 10, 20)


def _switching(seed=0, episodes=100, length=30, actions=2):
    rng = np.random.RandomState(seed)
    matrices = [
        np.asarray([[0.92, 0.05], [-0.04, 0.88]]),
        np.asarray([[0.80, -0.08], [0.10, 0.95]]),
    ]
    control = rng.normal(0.0, 0.15, size=(2, actions))
    states = []
    acts = []
    events = []
    episode_ids = []
    for episode in range(episodes):
        state = rng.normal(0.0, 0.5, size=2)
        regime = episode % 2
        for step in range(length):
            states.append(state + 0.005 * rng.normal(size=2))
            action = int(rng.randint(actions))
            acts.append(action)
            events.append([1.0, 0.0] if regime == 0 else [0.0, 1.0])
            episode_ids.append(episode)
            state = (
                matrices[regime] @ state
                + control[:, action]
                + 0.005 * rng.normal(size=2)
            )
    return (
        np.vstack(states),
        np.asarray(acts),
        np.asarray(events),
        np.asarray(episode_ids),
    )


def _flappy_events(bridge, replay):
    grouped = defaultdict(list)
    for row in replay:
        grouped[int(row.episode)].append(row)
    events = np.zeros((len(replay), 2), dtype=float)
    index_by_row = {id(row): index for index, row in enumerate(replay)}
    for items in grouped.values():
        items.sort(key=lambda row: int(row.step))
        last_cut = None
        for position, row in enumerate(items):
            obs = np.asarray(row.obs, dtype=float).reshape(-1)
            nobs = np.asarray(row.next_obs, dtype=float).reshape(-1)
            sigs = bridge._detect_signals(obs, nobs, row.signal)
            hits = [
                sig for sig in bridge._gate_cut_signals(sigs, position, last_cut)
                if sig in bridge.admitted and sig not in ("done", "pain")
            ]
            if hits:
                last_cut = position
                index = index_by_row[id(row)]
                events[index, 0] = 1.0 if hits[0] == "regime_enter" else 0.0
                events[index, 1] = 1.0 if hits[0] == "regime_exit" else 0.0
    return events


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
                actions_seq = [
                    int(actions[indices[position + offset]])
                    for offset in range(horizon)
                ]
                prediction = model.rollout(states[start], actions_seq)
                errors.append(np.asarray(prediction)[:raw_dim])
                actual.append(states[indices[position + horizon]][:raw_dim])
        if not errors:
            reports[str(horizon)] = {"support": 0}
            continue
        errors = np.vstack(errors)
        actual = np.vstack(actual)
        variance = np.var(actual, axis=0) + 1e-8
        reports[str(horizon)] = {
            "support": int(len(errors)),
            "nmse": float(np.mean(np.mean((errors - actual) ** 2, axis=0) / variance)),
        }
    return reports


def _run(name, states, actions, events, episodes, mode):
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
                try_events=True,
            ),
        ).fit(
            states[train], actions[train], episodes[train], events[train],
        )
        features = model.transform(
            states, actions, episodes,
            events if model.diagnostics()["chosen_events"] else None,
        )
        diagnostics = model.diagnostics()
        evaluation = _evaluate(
            model, features, actions, episodes, test_eps, raw_dim,
        )
        print(
            "%s auto strides=%s events=%s dim=%d mode=%s features=%d"
            % (
                name, diagnostics["chosen_strides"],
                diagnostics["chosen_events"],
                diagnostics["model"]["dim"], diagnostics["model"]["mode"],
                features.shape[1],
            ),
            flush=True,
        )
    else:
        use_events = mode == "event"
        if use_events:
            context = EventContext(EventContextConfig(
                include_interactions=True, include_action_interactions=True,
            )).fit(
                states[train], actions[train], events[train], episodes[train],
            )
            features = context.transform(states, actions, events, episodes)
        else:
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

    synthetic = _switching()
    bridge, replay = _collect_bridge(min_cut_gap=args.min_cut_gap)
    flappy_states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    flappy_actions = np.asarray([int(row.action) for row in replay])
    flappy_episodes = np.asarray([int(row.episode) for row in replay])
    flappy_events = _flappy_events(bridge, replay)

    report = {
        "synthetic_markov": _run(
            "synthetic", *synthetic, "markov",
        ),
        "synthetic_events": _run(
            "synthetic", *synthetic, "event",
        ),
        "synthetic_auto": _run(
            "synthetic", *synthetic, "auto",
        ),
        "flappy_markov": _run(
            "flappy", flappy_states, flappy_actions, flappy_events,
            flappy_episodes, "markov",
        ),
        "flappy_events": _run(
            "flappy", flappy_states, flappy_actions, flappy_events,
            flappy_episodes, "event",
        ),
        "flappy_auto": _run(
            "flappy", flappy_states, flappy_actions, flappy_events,
            flappy_episodes, "auto",
        ),
    }
    out = ROOT / "results" / "event_context_cross_task.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
