"""P2.1 node-internal prototype growth and pruning metrics.

The fixed node layout keeps ``φ`` dimension-stable, so P2.1 grows prototypes
inside each node from per-node error.  Terminal prototypes (pain or positive
goal) are protected from pruning.  Growth does not change the value/planner
path yet; this probe measures the growth policy and the per-node error it sees.

Usage:
    python probes/architecture_node_growth.py
"""
from __future__ import annotations

import sys
import time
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


BANK = NodeBank(
    [
        Node(
            id=0, name="position", kind="observed",
            start=0, stop=1, observed=True,
        ),
        Node(
            id=1, name="velocity", kind="latent",
            start=1, stop=2, observed=False,
        ),
    ],
    growth=True,
    max_per_node=6,
    max_terminal=2,
    birth_distance=0.6,
    birth_error=0.05,
    min_count=3,
    birth_cooldown=12,
)


def build_system(seed: int):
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
        node_bank=BANK,
    )


def main():
    start = time.perf_counter()
    system = build_system(seed=0)
    replay = []
    print("growth layout:", BANK.summary())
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
        growth = BANK.summary()["growth"]
        print(
            "round=%d return=%.2f pain=%.2f pred_err=%.5f "
            "node_err=%s protos=%s births=%d prunes=%d "
            "terminal_hits=%d terminal_protected=%d terminal_protos=%d"
            % (
                round_index,
                metrics["mean_return"],
                metrics["pain_rate"],
                metrics["mean_prediction_error"],
                np.array2string(node_error, precision=3),
                growth["prototypes"],
                growth["births"],
                growth["prunes"],
                growth["terminal_hits"],
                growth["terminal_protected"],
                growth["terminal_prototypes"],
            )
        )
    print("final growth summary:", BANK.summary()["growth"])
    print("elapsed_seconds=%.2f" % (time.perf_counter() - start))


if __name__ == "__main__":
    main()
