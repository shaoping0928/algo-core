"""Closed-loop A/B probe on a regime-switching control task + delayed control.

Positive control: ``SwitchingTrackEnv`` reverses actuator polarity across
``x = 0``, so a single flat ``RidgeWorldModel`` averages out control authority
while ``TaxonomyWorldModel`` splits into two local regimes and stabilizes.
Negative/delay control: ``DelayedCartPole(lag=2)`` verifies ``history_dim``
selection in ``TaxonomyWorldModel``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from core.arch import (
    SystemConfig,
    TaxonomyWorldModel,
    build_search_system,
    connect_world,
)
from core.legacy.env.cartpole_env import DelayedCartPole


class SwitchingTrackEnv:
    """2D track stabilizer whose actuator polarity flips at ``x = 0``."""

    def __init__(self, seed: int = 0, cap: int = 300):
        self.seed = int(seed)
        self.cap = int(cap)
        self.action_space = (0, 1)
        self.dt = 0.12
        self.x_limit = 1.5
        self.t = 0
        self._ep = 0
        self.dead = False
        self.state = np.zeros(2, dtype=float)
        self._last_dop = 1.0
        self.reset()

    def reset(self):
        rng = np.random.RandomState((self.seed + self._ep) & 0xFFFFFFFF)
        side = -1.0 if ((self.seed + self._ep) % 2 == 0) else 1.0
        self._ep += 1
        x = side * float(rng.uniform(0.35, 0.85))
        v = float(rng.uniform(-0.1, 0.1))
        self.state = np.asarray([x, v], dtype=float)
        self.t = 0
        self.dead = False
        self._last_dop = max(0.0, 1.0 - 0.5 * abs(x))
        return self.obs()

    def obs(self) -> np.ndarray:
        return self.state.astype(np.float32)

    def feedback(self) -> dict:
        return dict(
            dopamine=0.0 if self.dead else self._last_dop,
            pain=1.0 if self.dead else 0.0,
        )

    def step(self, action: int):
        x, v = float(self.state[0]), float(self.state[1])
        sign = 1.0 if x >= 0.4 else -1.0
        u = sign * (2.2 if int(action) == 1 else -2.2)
        v_next = 0.85 * v + self.dt * (1.2 * x + u)
        x_next = x + self.dt * v_next
        self.state = np.asarray([x_next, v_next], dtype=float)
        self.t += 1
        done = bool(abs(x_next) > self.x_limit)
        self.dead = done
        dop = 0.0 if done else max(0.0, 1.0 - 0.5 * abs(x_next))
        self._last_dop = dop
        return self.obs(), float(dop), done


def _run_one(spec):
    task, arm, seed = spec
    if task == "switching":
        cap, rounds, per_round, max_hist, worlds = 300, 6, 400, 0, 10
        factory = lambda s: connect_world(SwitchingTrackEnv(seed=int(s), cap=cap), action_space=(0, 1), lag=0)
    else:
        cap, rounds, per_round, max_hist, worlds = 500, 6, 500, 4, 5
        factory = lambda s: connect_world(DelayedCartPole(seed=int(s), lag=2, cap=cap), action_space=(0, 1), lag=0)

    cfg = SystemConfig(
        rounds=rounds, steps_per_round=per_round, max_episode_steps=cap,
        horizon=12, gamma=0.98, epsilon=0.25, epsilon_decay=0.65,
        min_epsilon=0.05, max_history=max_hist, replay_size=rounds * per_round,
        seed=int(seed),
    )
    sys_obj = build_search_system(
        factory, cfg,
        beam_width=64, step_stride=2, ridge=1e-6, drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0, value_weight=0.01,
        risk_weight=100.0, sum_pain_weight=0.5, n_trees=24, max_depth=6,
        ensemble_rounds=3, max_pos_weight=150.0, risk_target="horizon", td_iters=0,
        risk_model="forest", value_aggregation="terminal",
        value_target="td", value_td_iters=4, value_td_damping=0.5,
    )
    if arm == "taxonomy":
        world = TaxonomyWorldModel(
            sys_obj.world.state_dim,
            sys_obj.world.action_space,
            drop_terminal=True,
            robust_mad=0.0 if task == "switching" else 8.0,
            history_dim=max_hist,
            select_history=True,
            precision_target=0.99,
            min_support=30,
            max_features=sys_obj.world.state_dim + max_hist,
            ridge=1e-6,
            val_fraction=0.3,
            auto_split=True,
            max_depth=3,
            min_gain=0.02,
            abstract_parents=True,
            refit_full=True,
        )
        sys_obj.world = world
        sys_obj.policy.world = world

    rows = []
    for r in range(rounds):
        if r > 0:
            sys_obj.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * (cfg.epsilon_decay ** r))
        rows.extend(sys_obj.collect_round(per_round))
        sys_obj.fit(rows)

    m = sys_obj.evaluate(worlds=worlds, seed_base=2_000_000 + int(seed) * 1000)
    extra = ""
    if arm == "taxonomy":
        d = sys_obj.world.taxonomy.diagnostics()
        extra = (
            f" | nodes={d['nodes']} w_prec={d['weighted_precision']:.4f} "
            f"srv_prec={d['served_precision']:.4f} hist={sys_obj.world.active_history_dim}"
        )
    return (
        f"{task:13s} [{arm:8s}] seed={seed}: "
        f"steps={m['mean_steps']:6.1f} pain={m['pain_rate']:.2f}{extra}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="switching,cartpole_lag2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    specs = [(t, arm, s) for t in tasks for arm in ("baseline", "taxonomy") for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(_run_one, specs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
