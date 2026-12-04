"""Node regions and typed-edge metrics.

P2.1 is region growth inside a fixed node, not node-count growth.  The node
stays single-valued; regions only partition its value space.  Node relations
are recorded by EdgeBank as typed, supported edges.  This probe prints region
counts, region birth/prune activity, per-node error, and edge support by kind.

``--adaptive`` enables the opt-in lifecycle: recency-weighted utility,
dispersion-based splits, duplicate merging, and terminal protection only after
repeated evidence.  ``--quality`` adds held-out occupancy, distance and
terminal coverage.

Usage:
    python probes/architecture_node_regions.py
    python probes/architecture_node_regions.py --adaptive --quality --seed 0
"""
from __future__ import annotations

import argparse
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


def nearest_region(regions, local):
    best = None
    best_distance = np.inf
    for region in regions:
        distance = float(np.linalg.norm(region.center - local))
        if distance < best_distance:
            best = region
            best_distance = distance
    return best, float(best_distance)


def terminal_region_coverage(regions, rows, node):
    total = 0
    hit = 0
    for row in rows:
        region, _ = nearest_region(
            regions, row.state.as_array()[node.slice],
        )
        if region is None:
            continue
        total += 1
        if region.terminal:
            hit += 1
    return hit, total


def build_system(seed: int, bank, edges):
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
        node_bank=bank,
        edge_bank=edges,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    start = time.perf_counter()
    bank = make_bank(adaptive=args.adaptive)
    edges = EdgeBank()
    system = build_system(seed=args.seed, bank=bank, edges=edges)
    replay = []
    print("layout:", bank.summary()["layout"])
    print("adaptive:", bank.summary()["regions"]["adaptive"])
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
        regions = bank.summary()["regions"]
        edge_summary = edges.summary()
        print(
            "round=%d return=%.2f pain=%.2f pred_err=%.5f "
            "node_err=%s regions=%s births=%d prunes=%d splits=%d "
            "merges=%d releases=%d terminal=%d protected=%d "
            "edges=%d by_kind=%s edge_support=%.2f"
            % (
                round_index,
                metrics["mean_return"],
                metrics["pain_rate"],
                metrics["mean_prediction_error"],
                np.array2string(node_error, precision=3),
                regions["regions"],
                regions["region_births"],
                regions["region_prunes"],
                regions["splits"],
                regions["merges"],
                regions["terminal_releases"],
                regions["terminal_regions"],
                regions["protected_terminal_regions"],
                edge_summary["edges"],
                edge_summary["by_kind"],
                edge_summary["mean_support"],
            )
        )
    print("final regions:", bank.summary()["regions"])
    print("final edges:", edges.summary()["by_kind"])
    print("top edges:")
    for edge in edges.summary()["top"][:6]:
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
    if args.quality:
        old_epsilon = system.behavior.epsilon
        system.behavior.epsilon = 0.1
        validation = system.collect_round(steps=300)
        system.behavior.epsilon = old_epsilon
        bank_backup, edge_backup = system.node_bank, system.edge_bank
        system.node_bank = None
        system.edge_bank = None
        rows = system.encode_transitions(validation)
        system.node_bank, system.edge_bank = bank_backup, edge_backup
        terminal_rows = [
            row for row in rows
            if (
                float(row.signal.pain) > 0.5
                or (
                    bool(row.signal.done)
                    and float(row.signal.dopamine) > 0.5
                )
            )
        ]
        train_terminal_rows = [
            row for row in encoded
            if (
                float(row.signal.pain) > 0.5
                or (
                    bool(row.signal.done)
                    and float(row.signal.dopamine) > 0.5
                )
            )
        ]
        print("\nheld-out quality:")
        for node in bank.nodes:
            regions = bank.region_bank.regions[node.id]
            distances = []
            counts = {region.id: 0 for region in regions}
            terminal_by_region = {region.id: 0 for region in regions}
            for row in rows:
                region, distance = nearest_region(
                    regions, row.state.as_array()[node.slice],
                )
                distances.append(distance)
                if region is not None:
                    counts[region.id] += 1
            for row in terminal_rows:
                region, _ = nearest_region(
                    regions, row.state.as_array()[node.slice],
                )
                if region is not None:
                    terminal_by_region[region.id] += 1
            unused = [
                region.id for region in regions
                if counts[region.id] == 0
            ]
            in_terminal = sum(
                terminal_by_region[region.id]
                for region in regions if region.terminal
            )
            train_in, train_total = terminal_region_coverage(
                regions, train_terminal_rows, node,
            )
            print(
                "  node %d %-8s unused=%d/%d dist_p95=%.3f "
                "heldout_terminal=%d/%d train_terminal=%d/%d "
                "top_occupancy=%.2f"
                % (
                    node.id, node.name, len(unused), len(regions),
                    float(np.percentile(distances, 95))
                    if distances else 0.0,
                    in_terminal, len(terminal_rows),
                    train_in, train_total,
                    max(
                        (
                            counts[region.id] / max(len(rows), 1)
                            for region in regions
                        ),
                        default=0.0,
                    ),
                )
            )
            print(
                "    occupancy=%s"
                % {
                    region.id: round(
                        counts[region.id] / max(len(rows), 1), 3,
                    )
                    for region in regions
                }
            )

    print("elapsed_seconds=%.2f" % (time.perf_counter() - start))


if __name__ == "__main__":
    main()
