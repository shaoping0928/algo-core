"""Compare the world-model lookahead with the action-conditioned edge planner.

Both variants use the same RBF Q, PointMass environment and budget.  The edge
variant forecasts the next state with region-conditioned action-edge deltas and
blends the predicted Q/pain with the current Q prior.
"""
from __future__ import annotations

import argparse
import sys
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


def make_bank(adaptive: bool = False):
    return NodeBank(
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
        region_adaptive=adaptive,
        region_options=dict(
            recency_decay=0.99,
            split_min_count=16,
            terminal_min_hits=2,
            terminal_min_rate=0.2,
            terminal_ttl=200,
        ),
        max_per_node=6,
        max_terminal=2,
        birth_distance=0.6,
        birth_error=0.05,
        min_count=3,
        birth_cooldown=12,
    )


def run(seed: int, edge_planner: bool, cross: bool = False,
        refresh: bool = False, adaptive: bool = False,
        shrink: float = 5.0):
    config = SystemConfig(
        rounds=4, steps_per_round=300, max_episode_steps=30,
        horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=seed,
        edge_refresh=refresh,
    )
    bank = make_bank(adaptive=adaptive)
    edges = EdgeBank(record_cross=cross)
    system = build_reference_q_system(
        lambda value: PointMass(seed=value), config,
        memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500, lookahead=not edge_planner,
        edge_lookahead=edge_planner, edge_blend=0.5,
        edge_risk=1.0, edge_outcome=1.0,
        edge_prefer_cross=cross, edge_shrink=shrink,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5, node_bank=bank, edge_bank=edges,
    )
    history = system.run()
    metrics = system.evaluate(worlds=20)
    return history, metrics, len(edges.edges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--shrink", type=float, default=5.0)
    args = parser.parse_args()
    edge_name = "edge-lookahead"
    if args.cross:
        edge_name += "+cross"
    if args.refresh:
        edge_name += "+refresh"
    if args.adaptive:
        edge_name += "+adaptive"
    results = {}
    for name, edge_planner in (
        ("world-lookahead", False), (edge_name, True),
    ):
        results[name] = []
        print("\n== %s ==" % name)
        for seed in range(args.seeds):
            history, metrics, n_edges = run(
                seed, edge_planner, cross=args.cross,
                refresh=args.refresh, adaptive=args.adaptive,
                shrink=args.shrink,
            )
            results[name].append(metrics)
            print(
                "seed=%d return=%.2f pain=%.2f success=%.2f "
                "pred_err=%.5f edges=%d curve=%s"
                % (
                    seed, metrics["mean_return"], metrics["pain_rate"],
                    metrics["success_rate"],
                    metrics["mean_prediction_error"], n_edges,
                    [round(row["mean_return"], 2) for row in history],
                )
            )
    base = results["world-lookahead"]
    candidate = results[edge_name]
    wins = sum(
        left["mean_return"] > right["mean_return"]
        for left, right in zip(candidate, base)
    )
    print("%s vs world-lookahead: return wins %d/%d"
          % (edge_name, wins, len(base)))


if __name__ == "__main__":
    main()
