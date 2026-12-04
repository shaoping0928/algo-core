"""Compare the node/region/edge feature map with the RBF basis.

Both variants use the same PointMass environment, memory, Q learner and
budget.  The RBF variant ignores the node/region/edge features; the node
variant feeds raw node values, region activations and edge statistics into the
same fitted-Q learner.  This is a 3-seed screen; use a 6-seed confirmation if
the direction is promising.  ``--adaptive`` and ``--refresh`` switch the
improved region lifecycle and edge accounting; ``--cross`` records cross-node
edges for the edge group.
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


def run(seed: int, feature_map: str, node_edge_features: bool = True,
        node_include_rbf: bool = True, node_normalize: bool = True,
        node_feature_gate: bool = False, node_values: bool = True,
        node_regions: bool = True, adaptive: bool = False,
        refresh: bool = False, cross: bool = False):
    config = SystemConfig(
        rounds=4, steps_per_round=300, max_episode_steps=30,
        horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=seed,
        edge_refresh=refresh,
    )
    memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
    bank = make_bank(adaptive=adaptive)
    edges = EdgeBank(record_cross=cross)
    system = build_reference_q_system(
        lambda value: PointMass(seed=value), config, memory=memory,
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map=feature_map, normalize=(feature_map == "rbf"),
        risk_weight=1.0, replay_size=1500, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5, node_bank=bank, edge_bank=edges,
        node_values=node_values,
        node_regions=node_regions,
        node_edge_features=node_edge_features,
        node_include_rbf=node_include_rbf,
        node_normalize=node_normalize,
        node_feature_gate=node_feature_gate,
    )
    history = system.run()
    metrics = system.evaluate(worlds=20)
    return history, metrics


VARIANTS = {
    "rbf": dict(feature_map="rbf"),
    "node-all": dict(
        feature_map="node", node_feature_gate=True,
        node_values=True, node_regions=True, node_edge_features=True,
        node_include_rbf=True, node_normalize=False,
    ),
    "node-values": dict(
        feature_map="node", node_feature_gate=True,
        node_values=True, node_regions=False, node_edge_features=False,
        node_include_rbf=True, node_normalize=False,
    ),
    "node-regions": dict(
        feature_map="node", node_feature_gate=True,
        node_values=False, node_regions=True, node_edge_features=False,
        node_include_rbf=True, node_normalize=False,
    ),
    "node-edges": dict(
        feature_map="node", node_feature_gate=True,
        node_values=False, node_regions=False, node_edge_features=True,
        node_include_rbf=True, node_normalize=False,
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--variants", type=str,
        default="rbf,node-all,node-values,node-regions,node-edges",
    )
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--cross", action="store_true")
    args = parser.parse_args()
    wanted = {
        name.strip() for name in args.variants.split(",") if name.strip()
    }
    results = {}
    for name, options in VARIANTS.items():
        if name not in wanted:
            continue
        results[name] = []
        print("\n== %s ==" % name)
        for seed in range(args.seeds):
            history, metrics = run(
                seed, **options, adaptive=args.adaptive,
                refresh=args.refresh, cross=args.cross,
            )
            results[name].append(metrics)
            print(
                "seed=%d return=%.2f pain=%.2f success=%.2f "
                "pred_err=%.5f curve=%s"
                % (
                    seed, metrics["mean_return"], metrics["pain_rate"],
                    metrics["success_rate"],
                    metrics["mean_prediction_error"],
                    [round(row["mean_return"], 2) for row in history],
                )
            )
    if "rbf" in results:
        base = results["rbf"]
        for name, rows in results.items():
            if name == "rbf":
                continue
            wins = sum(
                candidate["mean_return"] > reference["mean_return"]
                for candidate, reference in zip(rows, base)
            )
            print("%s vs rbf: return wins %d/%d" % (name, wins, len(base)))


if __name__ == "__main__":
    main()
