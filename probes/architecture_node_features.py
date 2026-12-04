"""Compare the node/region/edge feature map with the RBF basis.

Both variants use the same PointMass environment, memory, Q learner and
budget.  The RBF variant ignores the node/region/edge features; the node
variant feeds raw node values, region activations and edge statistics into the
same fitted-Q learner.  This is a 3-seed screen; use a 6-seed confirmation if
the direction is promising.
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


def make_bank():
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
        max_per_node=6,
        max_terminal=2,
        birth_distance=0.6,
        birth_error=0.05,
        min_count=3,
        birth_cooldown=12,
    )


def run(seed: int, feature_map: str, node_edge_features: bool = True,
        node_include_rbf: bool = True, node_normalize: bool = True,
        node_feature_gate: bool = False):
    config = SystemConfig(
        rounds=4, steps_per_round=300, max_episode_steps=30,
        horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=seed,
    )
    memory = BeliefFilter(1, 1, gain=10.0, alpha=0.5)
    bank = make_bank()
    edges = EdgeBank()
    system = build_reference_q_system(
        lambda value: PointMass(seed=value), config, memory=memory,
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map=feature_map, normalize=(feature_map == "rbf"),
        risk_weight=1.0, replay_size=1500, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5, node_bank=bank, edge_bank=edges,
        node_edge_features=node_edge_features,
        node_include_rbf=node_include_rbf,
        node_normalize=node_normalize,
        node_feature_gate=node_feature_gate,
    )
    history = system.run()
    metrics = system.evaluate(worlds=20)
    return history, metrics


VARIANTS = [
    ("rbf", True, True, True, False),
    ("node", True, False, True, False),
    ("node+rbf", True, True, True, False),
    ("node+rbf-no-norm", True, True, False, False),
    ("node-gated", True, True, False, True),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--variants", type=str,
        default="rbf,node,node+rbf,node+rbf-no-norm,node-gated",
    )
    args = parser.parse_args()
    wanted = {
        name.strip() for name in args.variants.split(",") if name.strip()
    }
    results = {}
    for name, edge_features, include_rbf, normalize, gate in VARIANTS:
        if name not in wanted:
            continue
        feature_map = "node" if name.startswith("node") else "rbf"
        results[name] = []
        print("\n== %s ==" % name)
        for seed in range(args.seeds):
            history, metrics = run(
                seed, feature_map, edge_features, include_rbf, normalize,
                gate,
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
