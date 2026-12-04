"""Compare edge-delta conditioning schemes on held-out transitions.

The node/edge layer currently records self action edges ``(node, region,
action) -> delta``.  This probe asks whether that conditioning actually
predicts the next node delta, and whether a source node's region predicts
another node's delta better than a global per-action mean.

For each seed it trains the standard node-aware PointMass stack, collects a
held-out batch with the learned policy, then compares per target node:

  zero                 no delta
  global               mean delta per (target, action)
  edge                 online stored self-edge mean
  cell_refreshed       self cell mean recomputed on the final regions
  edge_shrink_*        stored self-edge mean shrunk toward the global mean
  cell_shrink_*        refreshed cell mean shrunk toward the global mean
  cross_<source>       mean delta for (target, source region, action)
  cross_<source>_shrink_*

This is a diagnostic, not a control result.  It tells us where the edge
topology has information before another planner experiment.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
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


def build(seed, adaptive=False, refresh=False):
    bank = NodeBank(
        [
            Node(id=0, name="position", kind="observed",
                 start=0, stop=1, observed=True),
            Node(id=1, name="velocity", kind="latent",
                 start=1, stop=2, observed=False),
        ],
        region_growth=True, region_adaptive=adaptive,
        region_options=dict(
            recency_decay=0.99,
            split_min_count=16,
            terminal_min_hits=2,
            terminal_min_rate=0.2,
            terminal_ttl=200,
        ),
        max_per_node=6, max_terminal=2,
        birth_distance=0.6, birth_error=0.05, min_count=3,
        birth_cooldown=12,
    )
    edges = EdgeBank()
    config = SystemConfig(
        rounds=4, steps_per_round=300, max_episode_steps=30,
        horizon=3, epsilon=0.5, epsilon_decay=0.5, seed=seed,
        edge_refresh=refresh,
    )
    system = build_reference_q_system(
        lambda value: PointMass(seed=value), config,
        memory=BeliefFilter(1, 1, gain=10.0, alpha=0.5),
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="rbf", normalize=True, risk_weight=1.0,
        replay_size=1500, lookahead=True,
        lookahead_blend=0.5, lookahead_risk=0.0,
        veto_threshold=0.5, node_bank=bank, edge_bank=edges,
    )
    return system, bank, edges


def nearest(regions, local):
    best = None
    best_distance = np.inf
    for region in regions:
        distance = float(np.linalg.norm(region.center - local))
        if distance < best_distance:
            best = region
            best_distance = distance
    return best


def assign(bank, state):
    values = state.as_array()
    result = {}
    for node in bank.nodes:
        result[node.id] = nearest(
            bank.region_bank.regions[node.id], values[node.slice],
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for seed in range(args.seeds):
        print("\n######## seed=%d" % seed)
        system, bank, edges = build(
            seed, adaptive=args.adaptive, refresh=args.refresh,
        )
        replay = []
        for round_index in range(system.config.rounds):
            if round_index > 0:
                system.behavior.epsilon = max(
                    system.config.min_epsilon,
                    system.config.epsilon
                    * (system.config.epsilon_decay ** round_index),
                )
            transitions = system.collect_round()
            replay.extend(transitions)
            if len(replay) > system.config.replay_size:
                replay = replay[-system.config.replay_size:]
            system.fit(replay)

        old_epsilon = system.behavior.epsilon
        system.behavior.epsilon = 0.1
        validation = system.collect_round(steps=300)
        system.behavior.epsilon = old_epsilon
        bank_backup, edge_backup = system.node_bank, system.edge_bank
        system.node_bank = None
        system.edge_bank = None
        train_rows = system.encode_transitions(replay)
        val_rows = system.encode_transitions(validation)
        system.node_bank, system.edge_bank = bank_backup, edge_backup

        global_values = defaultdict(list)
        self_cell_values = defaultdict(list)
        cross_values = defaultdict(list)
        for row in train_rows:
            state = row.state.as_array()
            nxt = row.next_state.as_array()
            regions = assign(bank, row.state)
            for target in bank.nodes:
                delta = nxt[target.slice] - state[target.slice]
                action = int(row.action)
                global_values[(target.id, action)].append(delta)
                self_cell_values[
                    (target.id, regions[target.id].id, action)
                ].append(delta)
                for source in bank.nodes:
                    if source.id == target.id:
                        continue
                    cross_values[
                        (target.id, source.id, regions[source.id].id, action)
                    ].append(delta)

        global_mean = {key: np.mean(value, axis=0)
                       for key, value in global_values.items()}
        self_cell_mean = {key: np.mean(value, axis=0)
                          for key, value in self_cell_values.items()}
        cross_mean = {key: np.mean(value, axis=0)
                      for key, value in cross_values.items()}
        edge_lookup = {
            (edge.source, int(edge.region), int(edge.action)): edge
            for edge in edges.edges.values()
            if edge.kind == "action" and edge.region is not None
        }

        predictors = defaultdict(list)
        rows_by_node = defaultdict(int)
        for row in val_rows:
            state = row.state.as_array()
            nxt = row.next_state.as_array()
            regions = assign(bank, row.state)
            action = int(row.action)
            for target in bank.nodes:
                actual = nxt[target.slice] - state[target.slice]
                rows_by_node[target.id] += 1

                def add(name, prediction):
                    if prediction is not None:
                        predictors[(name, target.id)].append(
                            float(np.mean(np.abs(prediction - actual)))
                        )

                add("zero", np.zeros_like(actual))
                base = global_mean.get((target.id, action))
                add("global", base)
                if base is None:
                    continue

                cell_key = (target.id, regions[target.id].id, action)
                edge = edge_lookup.get(cell_key)
                edge_mean = (
                    edge.mean_delta
                    if edge is not None and edge.mean_delta is not None
                    else None
                )
                add("edge", edge_mean)
                add("cell_refreshed", self_cell_mean.get(cell_key))

                if edge_mean is not None and edge is not None:
                    support = float(edge.support)
                    for k in (3.0, 10.0):
                        alpha = support / (support + k)
                        add(
                            "edge_shrink_%g" % k,
                            base + alpha * (edge_mean - base),
                        )
                if cell_key in self_cell_mean:
                    support = float(len(self_cell_values[cell_key]))
                    for k in (3.0, 10.0):
                        alpha = support / (support + k)
                        add(
                            "cell_shrink_%g" % k,
                            base + alpha
                            * (self_cell_mean[cell_key] - base),
                        )

                for source in bank.nodes:
                    if source.id == target.id:
                        continue
                    cross_key = (
                        target.id, source.id,
                        regions[source.id].id, action,
                    )
                    prediction = cross_mean.get(cross_key)
                    add("cross_%d" % source.id, prediction)
                    if prediction is not None:
                        support = float(len(cross_values[cross_key]))
                        for k in (3.0, 10.0):
                            alpha = support / (support + k)
                            add(
                                "cross_%d_shrink_%g" % (source.id, k),
                                base + alpha * (prediction - base),
                            )

        names = sorted({name for name, _ in predictors})
        for node in bank.nodes:
            print("target node %d %s rows=%d"
                  % (node.id, node.name, rows_by_node[node.id]))
            for name in names:
                values = predictors.get((name, node.id), [])
                if values:
                    print("  %-20s n=%3d mae=%.5f"
                          % (name, len(values), float(np.mean(values))))
            print()


if __name__ == "__main__":
    main()
