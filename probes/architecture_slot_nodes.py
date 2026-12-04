"""Structural smoke test for the fixed-slot NodeBank.

The state dimension stays at ``max_nodes * slot_dim`` while slots are
activated and deactivated.  Inactive slots are zeroed, masked out of node
errors/regions, and kept as zero columns in the fixed-width node feature map.
This probe uses PointMass only to exercise the closed loop; it makes no claim
that the extra slot carries useful information yet.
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
    EdgeBank,
    NodeFeatureMap,
    PointMass,
    SlotNodeBank,
    SystemConfig,
    build_reference_q_system,
)


def make_bank():
    return SlotNodeBank(
        max_nodes=3,
        slot_dim=1,
        active=2,
        kinds=["observed", "latent", "latent"],
        names=["position", "velocity", "extra"],
        region_growth=True,
        region_options=dict(recency_decay=0.99),
        max_per_node=2,
        max_terminal=1,
        birth_distance=0.6,
        birth_error=0.05,
        min_count=2,
        birth_cooldown=4,
    )


def main():
    bank = make_bank()
    edges = EdgeBank()
    config = SystemConfig(
        rounds=1, steps_per_round=60, max_episode_steps=10,
        horizon=2, epsilon=0.4, epsilon_decay=0.5, seed=0,
    )
    system = build_reference_q_system(
        lambda seed: PointMass(seed=seed), config,
        memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
        quadratic=True, ridge=1e-2, inner_iters=2, tau=0.3,
        node_bank=bank, edge_bank=edges,
    )
    feature_map = NodeFeatureMap(
        bank, edge_bank=edges, include_rbf=False, normalize=False,
    )
    encoded = system.fit(system.collect_round())
    state = encoded[0].state
    print("before:", bank.summary())
    print("state_dim=%d masks=%s" % (
        state.dim, state.node_ids.tolist(),
    ))
    print("feature_dim=%d node_error=%d"
          % (feature_map.dim, encoded[0].node_error.size))

    extra = bank.activate(2, name="extra", kind="latent")
    state = system.state(np.asarray([0.5]), np.zeros(0))
    print("\nafter activate:", bank.summary())
    print("extra=%s state_dim=%d masks=%s active=%s"
          % (
              extra.active, state.dim, state.node_ids.tolist(),
              [node.id for node in bank.nodes],
          ))
    print("feature_dim=%d" % feature_map.dim)
    print("feature_vector=", np.array2string(
        feature_map.transform(state), precision=3,
    ))

    bank.deactivate(1)
    state = system.state(np.asarray([0.5]), np.zeros(0))
    print("\nafter deactivate:", bank.summary())
    print("state_dim=%d masks=%s active=%s zeroed=%s"
          % (
              state.dim, state.node_ids.tolist(),
              [node.id for node in bank.nodes],
              float(state.as_array()[1]),
          ))
    print("feature_dim=%d" % feature_map.dim)


if __name__ == "__main__":
    main()
