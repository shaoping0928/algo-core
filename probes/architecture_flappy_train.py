"""Train the architecture loop on the existing Flappy world.

The world cap is longer than the episode budget, so living through the
budget is a timeout and a crash is pain. Return is the sum of dopamine,
one unit for each frame alive. A never-flap policy and the world's own
scripted flap are scored on the same budgets and seeds.
"""

import json
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_reference_q_system, make_flappy_env
from core.arch.world import connect_world
from core.legacy.env.flappy import Flappy


BUDGET = 200
WORLDS = 10
SEED_BASE = 10_000


def baselines():
    rows = []
    for world in range(WORLDS):
        for name, policy in (
            ("never_flap", lambda obs: 0),
            ("scripted", lambda obs: 1 if obs[3] > 0.02 else 0),
        ):
            env = connect_world(Flappy(SEED_BASE + world, max_t=1000))
            obs = env.reset()
            alive = 0.0
            crashed = False
            for _ in range(BUDGET):
                obs, signal, done = env.step(policy(obs))
                alive += float(signal.dopamine)
                if signal.pain > 0.5 or done:
                    crashed = True
                    break
            rows.append({
                "policy": name,
                "world": world,
                "return": alive,
                "crashed": crashed,
            })
    summary = {}
    for name in ("never_flap", "scripted"):
        group = [row for row in rows if row["policy"] == name]
        summary[name] = {
            "mean_return": float(np.mean([row["return"] for row in group])),
            "crash_rate": float(np.mean([row["crashed"] for row in group])),
        }
    return summary


def main():
    config = SystemConfig(
        rounds=6,
        steps_per_round=800,
        max_episode_steps=BUDGET,
        horizon=1,
        epsilon=0.3,
        epsilon_decay=0.7,
        min_epsilon=0.05,
        seed=0,
        replay_size=3000,
    )
    system = build_reference_q_system(
        make_flappy_env(max_t=1000),
        config,
        quadratic=True,
        ridge=1e-2,
        inner_iters=6,
        tau=0.4,
        feature_map="quadratic",
        replay_size=3000,
    )
    history = system.run()
    learned = []
    for row in history:
        learned.append({
            "round": int(row["round"]),
            "mean_return": float(row["mean_return"]),
            "mean_steps": float(row["mean_steps"]),
            "pain_rate": float(row["pain_rate"]),
            "timeout_rate": float(row["timeout_rate"]),
            "success_rate": float(row["success_rate"]),
        })
    report = {
        "episode_budget": BUDGET,
        "eval_worlds": WORLDS,
        "baselines": baselines(),
        "learned": learned,
    }
    path = Path("results") / "architecture_flappy_train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
