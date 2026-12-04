"""Node regions and typed-edge metrics.

P2.1 is region growth inside a fixed node, not node-count growth.  The node
stays single-valued; regions only partition its value space.  Node relations
are recorded by EdgeBank as typed, supported edges.  This probe prints region
counts, region birth/prune activity, per-node error, and edge support by kind.

Usage:
    python probes/architecture_node_regions.py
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
    EdgeBank,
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
    region_growth=True,
    max_per_node=6,
    max_terminal=2,
    birth_distance=0.6,
    birth_error=0.05,
    min_count=3,
    birth_cooldown=12,
)
EDGES = EdgeBank()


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
        edge_bank=EDGES,
    )


def main():
    start = time.perf_counter()
    system = build_system(seed=0)
    replay = []
    print("layout:", BANK.summary()["layout"])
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
        regions = BANK.summary()["regions"]
        edge_summary = EDGES.summary()
        print(
            "round=%d return=%.2f pain=%.2f pred_err=%.5f "
            "node_err=%s regions=%s region_births=%d region_prunes=%d "
            "terminal_regions=%d edges=%d by_kind=%s edge_support=%.2f"
            % (
                round_index,
                metrics["mean_return"],
                metrics["pain_rate"],
                metrics["mean_prediction_error"],
                np.array2string(node_error, precision=3),
                regions["regions"],
                regions["region_births"],
                regions["region_prunes"],
                regions["terminal_regions"],
                edge_summary["edges"],
                edge_summary["by_kind"],
                edge_summary["mean_support"],
            )
        )
    print("final regions:", BANK.summary()["regions"])
    print("final edges:", EDGES.summary()["by_kind"])
    print("top edges:")
    for edge in EDGES.summary()["top"][:6]:
        print(
            "  %s %s->%s a=%s lag=%s support=%d weight=%.3f "
            "unc=%.3f delta=%s"
            % (
                edge["kind"], edge["source"], edge["target"],
                edge["action"], edge["lag"], edge["support"],
                edge["weight"], edge["uncertainty"],
                edge["mean_delta"],
            )
        )
    print("elapsed_seconds=%.2f" % (time.perf_counter() - start))


if __name__ == "__main__":
    main()
