"""Read-only P0 audit probe for StateTaxonomy per-edge precision & support."""
from __future__ import annotations

import sys
import numpy as np

from core.arch.predictive_state import PredictiveState, PredictiveStateConfig
from core.arch.state_taxonomy import Constraint, StateTaxonomy
from core.arch.world import make_flappy_env
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum


def _make_switching_system(n_episodes: int = 40, ep_len: int = 30, seed: int = 0):
    rng = np.random.RandomState(seed)
    states, actions, episodes = [], [], []
    for ep in range(n_episodes):
        x = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5)], dtype=float)
        for _ in range(ep_len):
            a = int(rng.randint(0, 2))
            states.append(x.copy())
            actions.append(a)
            episodes.append(ep)
            if x[0] <= 0.0:
                nx = np.asarray([0.8 * x[0] + 0.3 * a + 0.1, 0.6 * x[1] - 0.2 * a], dtype=float)
            else:
                nx = np.asarray([-0.7 * x[0] - 0.4 * a + 0.2, 0.9 * x[1] + 0.3 * a], dtype=float)
            x = nx
    return np.asarray(states), np.asarray(actions), np.asarray(episodes)


def _collect_flappy(steps: int = 4000, lag: int = 3, seed: int = 0):
    rng = np.random.RandomState(seed)
    factory = make_flappy_env(max_t=400, lag=lag)
    states, actions, episodes = [], [], []
    ep = 0
    while len(states) < steps:
        env = factory(seed + ep)
        obs = env.reset()
        done = False
        while not done and len(states) < steps:
            a = int(rng.rand() < 0.12)
            states.append(np.asarray(obs, dtype=float))
            actions.append(a)
            episodes.append(ep)
            obs, _sig, done = env.step(a)
        ep += 1
    return np.asarray(states), np.asarray(actions), np.asarray(episodes)


def _collect_env(env_cls, steps: int = 3000, lag: int = 0, seed: int = 0):
    rng = np.random.RandomState(seed)
    states, actions, episodes = [], [], []
    ep = 0
    while len(states) < steps:
        env = env_cls(seed=seed + ep, lag=lag)
        obs = env.reset()
        done = False
        n_act = len(getattr(env, "action_space", (0, 1)))
        while not done and len(states) < steps:
            a = int(rng.randint(0, n_act))
            states.append(np.asarray(obs, dtype=float))
            actions.append(a)
            episodes.append(ep)
            obs, _dop, done = env.step(a)
        ep += 1
    return np.asarray(states), np.asarray(actions), np.asarray(episodes)


def main() -> None:
    print("=== P1 StateTaxonomy Audit: Synthetic Switching System (auto_split=True) ===")
    S_sw, A_sw, E_sw = _make_switching_system()
    tax_flat = StateTaxonomy(precision_target=0.9, min_support=20, max_features=6, auto_split=False)
    rep_root = tax_flat.fit(S_sw, A_sw, E_sw)
    print(f"Flat root only: weighted_precision={rep_root.weighted_precision:.4f} edges={rep_root.total_edges}")
    tax_sw = StateTaxonomy(precision_target=0.9, min_support=20, max_features=6, auto_split=True)
    rep_split = tax_sw.fit(S_sw, A_sw, E_sw)
    print(f"Auto-split taxonomy: nodes={len(tax_sw.nodes)} weighted_precision={rep_split.weighted_precision:.4f} retained={rep_split.retained_edges}/{rep_split.total_edges}")
    if tax_sw.diagnostics()["parent_abstractions"]:
        print(f"  parent_abstractions={tax_sw.diagnostics()['parent_abstractions']}")
    for nid, node in sorted(tax_sw.nodes.items()):
        if node.constraints:
            print(f"  node {nid}: constraints={node.constraints}")
    for es in rep_split.edge_summaries:
        print(f"  edge {es['src']}->{es['dst']}: sup={es['support']} prec={es['precision']:.4f} corr={es['corr']:.4f} rmse={es['rmse']:.4f} held_out={es['held_out']}")
    for es in tax_sw.diagnostics()["source_edges"]:
        print(f"  source {es['src']}: sup={es['support']} prec={es['precision']:.4f} held_out={es['held_out']}")
    for es in tax_sw.diagnostics()["parent_edges"]:
        print(f"  parent {es['src']}: sup={es['support']} prec={es['precision']:.4f} held_out={es['held_out']}")

    print("\n=== P1 StateTaxonomy Audit: Flappy (lag=3, 4000f) vs flat PredictiveState ===")
    S_fl, A_fl, E_fl = _collect_flappy()
    tax_fl = StateTaxonomy(precision_target=0.9, min_support=30, max_features=6, auto_split=True)
    rep_fl = tax_fl.fit(S_fl, A_fl, E_fl)
    print(f"Flappy taxonomy: nodes={len(tax_fl.nodes)} weighted_precision={rep_fl.weighted_precision:.4f} retained={rep_fl.retained_edges}/{rep_fl.total_edges}")
    for es in rep_fl.edge_summaries:
        print(f"  edge {es['src']}->{es['dst']}: sup={es['support']} prec={es['precision']:.4f} corr={es['corr']:.4f} rmse={es['rmse']:.4f}")
    ps = PredictiveState(PredictiveStateConfig(horizons=(1, 5, 10), val_fraction=0.3))
    ps.fit(S_fl, A_fl, E_fl)
    print(f"Flat PredictiveState summary: {ps.diagnostics()}")

    for label, env_cls, lag in (
        ("CartPole(lag=0)", DelayedCartPole, 0),
        ("DelayedCartPole(lag=2)", DelayedCartPole, 2),
        ("Pendulum(lag=0)", DelayedPendulum, 0),
    ):
        S_t, A_t, E_t = _collect_env(env_cls, steps=3000, lag=lag, seed=10)
        tax_t = StateTaxonomy(precision_target=0.9, min_support=30, max_features=6, auto_split=True)
        rep_t = tax_t.fit(S_t, A_t, E_t)
        print(f"\n=== P2 Cross-Task Audit: {label} (3000f) ===")
        print(f"  nodes={len(tax_t.nodes)} weighted_precision={rep_t.weighted_precision:.4f} retained={rep_t.retained_edges}/{rep_t.total_edges}")
        for es in rep_t.edge_summaries:
            print(f"  edge {es['src']}->{es['dst']}: sup={es['support']} prec={es['precision']:.4f} corr={es['corr']:.4f} rmse={es['rmse']:.4f}")


if __name__ == "__main__":
    main()
