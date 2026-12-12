"""Score the architecture Q loop on the same Flappy budget as the legacy run.

Training seed 100, 2000 real frames, action delay 3. Evaluation worlds are
2000000..2040000, the same ids the legacy runner uses for eval seeds
200-204. The episode stops at 2000 frames or death. The score is frames
lived.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core" / "legacy" / "env"))
sys.path.insert(0, str(ROOT / "core" / "legacy" / "planning"))

from core.arch import (
    SystemConfig,
    build_reference_q_system,
    build_search_system,
    connect_world,
)
from core.arch.types import advance_action_history
from latent_world import latent


TRAIN_SEED = 100
TRAIN_FRAMES = 2000
EVAL_SEEDS = (200, 201, 202, 203, 204)
CAP = 2000
LAG = 3


class LegacyWorld:
    """The legacy delayed Flappy world, through the shared contract."""

    def __init__(self, env_seed: int):
        self.env = latent[LAG](int(env_seed))
        self.action_space = (0, 1)

    def reset(self):
        self.env.reset()
        return self.obs()

    def obs(self):
        return np.asarray(self.env.obs(), dtype=float)

    def step(self, action: int):
        self.env.step(int(action))
        return self.obs(), 0.0, bool(self.env.dead)

    def feedback(self):
        return self.env.feedback()


def train_factory(index: int) -> object:
    return connect_world(LegacyWorld(TRAIN_SEED * 10000 + int(index)))


def play(system, env_seed: int) -> dict:
    with system.evaluation_mode():
        return _play(system, env_seed)


def _play(system, env_seed: int) -> dict:
    env = connect_world(LegacyWorld(env_seed))
    obs = env.reset()
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    system._reset_node_circuit(obs)
    system._begin_stage_demand()
    history = np.zeros(0, dtype=float)
    flaps = 0
    frames = 0
    while frames < CAP and not env.world.env.dead:
        state = system.state(obs, history)
        action = int(system.policy.act(state, history=history))
        flaps += int(action == 1)
        previous = obs
        obs, signal, done = env.step(action)
        if system.stage_bridge is not None:
            system.stage_bridge.observe_step(previous, obs, signal, done)
        system.memory.update(obs, signal)
        system._step_node_circuit(obs)
        system._advance_stage_demand(obs)
        history = advance_action_history(history, action, system.config.max_history)
        frames += 1
    return {
        "env_seed": int(env_seed),
        "frames": int(frames),
        "passes": int(env.world.env.passed),
        "flap_rate": float(flaps / max(frames, 1)),
        "alive": not bool(env.world.env.dead),
    }


def _run_search(frames: int, rounds: int, horizon: int, beam_width: int) -> tuple:
    per_round = max(1, int(frames) // max(int(rounds), 1))
    system = build_search_system(
        train_factory,
        SystemConfig(
            rounds=int(rounds),
            steps_per_round=per_round,
            max_episode_steps=CAP,
            horizon=int(horizon),
            gamma=0.98,
            epsilon=0.25,
            epsilon_decay=0.65,
            min_epsilon=0.05,
            seed=0,
            replay_size=int(frames),
        ),
        beam_width=int(beam_width),
    )
    replay = []
    for round_index in range(int(rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > int(frames):
            replay = replay[-int(frames):]
        system.fit(replay)
    return system, len(replay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack", choices=("search", "wired", "q"), default="search")
    parser.add_argument("--frames", type=int, default=TRAIN_FRAMES)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=64)
    parser.add_argument("--eval-count", type=int, default=len(EVAL_SEEDS))
    args = parser.parse_args()

    if args.stack == "search":
        system, trained_frames = _run_search(
            args.frames, args.rounds, args.horizon, args.beam_width,
        )
        stack_name = "architecture_search"
    else:
        system = build_reference_q_system(
            train_factory,
            SystemConfig(
                rounds=1,
                steps_per_round=int(args.frames),
                max_episode_steps=int(args.frames),
                horizon=1,
                epsilon=0.3,
                seed=0,
                replay_size=0,
                stage_wiring=(args.stack == "wired"),
            ),
            quadratic=True,
            ridge=1e-2,
            inner_iters=6,
            tau=0.4,
            feature_map="quadratic",
        )
        rows = system.collect_round()
        system.fit(rows)
        trained_frames = len(rows)
        stack_name = "architecture_q_wired" if args.stack == "wired" else "architecture_q"

    demand = getattr(system.planner, "demand", None)
    eval_seeds = tuple(range(200, 200 + int(args.eval_count)))
    evals = [play(system, seed * 10000) for seed in eval_seeds]
    report = {
        "stack": stack_name,
        "train_seed": TRAIN_SEED,
        "train_frames": int(trained_frames),
        "lag": LAG,
        "cap": CAP,
        "demand_factor": None if demand is None else list(demand.factor_ids),
        "decisions": int(getattr(system.planner, "decisions", 0)),
        "changed_decisions": int(getattr(system.planner, "changes", 0)),
        "rewarded_decisions": int(getattr(system.planner, "rewarded", 0)),
        "effect_steps": int(getattr(system.planner, "effect_steps", 0)),
        "action_effects": {
            str(action): float(value)
            for action, value in getattr(system.planner, "action_effects", {}).items()
        },
        "mean_frames": float(np.mean([row["frames"] for row in evals])),
        "median_frames": float(np.median([row["frames"] for row in evals])),
        "mean_passes": float(np.mean([row["passes"] for row in evals])),
        "evals": evals,
    }
    out_name = f"flappy_compare_{args.stack}.json"
    path = ROOT / "results" / out_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
