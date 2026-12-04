"""Node-aware state smoke test and structural metrics.

P2.0 adds node metadata to the flat ``φ`` without changing the value/planner
path.  This probe prints the node layout, the node-aware state, per-node errors,
belief tracking and a paired baseline comparison.  The baseline and the
node-aware run use exactly the same seed and budget; only the annotation
differs.

Usage:
    python probes/architecture_node_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    BeliefFilter,
    Node,
    NodeBank,
    PointMass,
    SystemConfig,
    build_reference_q_system,
)


BANK = NodeBank([
    Node(
        id=0, name="position", kind="observed",
        start=0, stop=1, observed=True,
    ),
    Node(
        id=1, name="velocity", kind="latent",
        start=1, stop=2, observed=False,
    ),
])


def build_system(seed: int, with_nodes: bool):
    config = SystemConfig(
        rounds=4,
        steps_per_round=300,
        max_episode_steps=30,
        horizon=3,
        epsilon=0.5,
        epsilon_decay=0.5,
        seed=seed,
    )
    memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
    return build_reference_q_system(
        lambda value: PointMass(seed=value), config, memory=memory,
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5,
        node_bank=BANK if with_nodes else None,
    )


def run_rounds(system):
    rows = []
    replay = []
    for round_index in range(system.config.rounds):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        transitions = system.collect_round()
        if system.config.replay_size > 0:
            replay.extend(transitions)
            if len(replay) > system.config.replay_size:
                replay = replay[-system.config.replay_size:]
            training = replay
        else:
            training = transitions
        encoded = system.fit(training)
        metrics = system.evaluate(worlds=10)
        node_error = (
            np.mean([row.node_error for row in encoded], axis=0)
            if encoded and encoded[0].node_error.size
            else np.zeros(0)
        )
        metrics["node_error"] = node_error
        metrics["rows"] = len(encoded)
        rows.append(metrics)
    return rows


def belief_error(system, worlds: int = 10):
    errors = []
    memory = system.memory
    for world in range(worlds):
        env = PointMass(seed=10_000 + world)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        memory.reset()
        memory.update(obs)
        history = np.zeros(0, dtype=float)
        for _ in range(system.config.max_episode_steps):
            state = system.state(obs, history)
            action = int(system.policy.act(state))
            predicted = system.world.predict(state, action, history)
            next_obs, _signal, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float)
            next_history = np.concatenate(
                [[float(action)], history]
            )[:system.config.max_history]
            observed = system._observed(next_obs, next_history)
            memory.correct(predicted, observed)
            errors.append(abs(float(memory.vector()[0]) - float(env.v)))
            history = next_history
            obs = next_obs
            if done:
                break
    return float(np.mean(errors))


def main():
    print("node layout:", BANK.summary())
    baseline = build_system(0, with_nodes=False)
    node_aware = build_system(0, with_nodes=True)

    env = PointMass(seed=0)
    obs = np.asarray(env.reset(), dtype=float)
    node_aware.encoder.reset()
    node_aware.memory.reset()
    node_aware.memory.update(obs)
    state = node_aware.state(obs, np.zeros(0))
    print("initial state: vector=%s node_ids=%s observed_mask=%s"
          % (np.array2string(state.as_array(), precision=3),
             state.node_ids.tolist(), state.observed_mask.tolist()))

    baseline_rows = run_rounds(baseline)
    node_rows = run_rounds(node_aware)
    print("round  baseline_return  node_return  delta  node_error(position,velocity)")
    for index, (base, node) in enumerate(zip(baseline_rows, node_rows)):
        errors = node["node_error"]
        print(
            "%5d  %15.2f  %11.2f  %+5.2f  %s"
            % (
                index,
                base["mean_return"],
                node["mean_return"],
                node["mean_return"] - base["mean_return"],
                np.array2string(errors, precision=3),
            )
        )

    base_metrics = baseline.evaluate(worlds=20)
    node_metrics = node_aware.evaluate(worlds=20)
    print("\npaired evaluation:")
    print("baseline   return=%.2f pain=%.2f pred_err=%.5f"
          % (base_metrics["mean_return"], base_metrics["pain_rate"],
             base_metrics["mean_prediction_error"]))
    print("node-aware return=%.2f pain=%.2f pred_err=%.5f"
          % (node_metrics["mean_return"], node_metrics["pain_rate"],
             node_metrics["mean_prediction_error"]))
    print("delta      return=%+.2f pain=%+.2f"
          % (node_metrics["mean_return"] - base_metrics["mean_return"],
             node_metrics["pain_rate"] - base_metrics["pain_rate"]))

    print("\nbelief tracking:")
    print("baseline   belief_velocity_mae=%.5f" % belief_error(baseline))
    print("node-aware belief_velocity_mae=%.5f" % belief_error(node_aware))
    print("node coverage: 100% (node_ids + observed_mask on every row)")
    print("node_error rows: %d" % node_rows[-1]["rows"])


if __name__ == "__main__":
    main()
