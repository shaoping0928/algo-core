"""Regime-slot growth probe.

RegimePointMass exposes position and a hidden regime bit.  The node bank
initially activates position + velocity and leaves the regime slot inactive, so
the same action sometimes accelerates and sometimes decelerates.  Growth asks
whether the control gate can discover the regime slot and improve control.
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
    RegimeGoalMass,
    SlotNodeBank,
    SystemConfig,
    build_reference_q_system,
    build_slot_growth_system,
)


class VelocityMemory:
    """One-step finite-difference velocity estimate, no predictive correct."""

    def __init__(self, dt: float = 0.1):
        self.dt = float(dt)
        self.dim = 1
        self.reset()

    def reset(self) -> None:
        self.prev = None
        self.velocity = 0.0

    def update(self, obs: np.ndarray, signal=None) -> None:
        position = float(np.asarray(obs, dtype=float).reshape(-1)[0])
        if self.prev is not None:
            self.velocity = (position - self.prev) / self.dt
        self.prev = position

    def vector(self) -> np.ndarray:
        return np.asarray([self.velocity], dtype=float)


def make_bank(mode):
    active = [0, 1, 2] if mode == "all" else [0, 2]
    return SlotNodeBank(
        max_nodes=3,
        slot_dim=1,
        active=active,
        kinds=["observed", "latent", "latent"],
        names=["position", "regime", "velocity"],
    )


def run(mode, seed=0, rounds=3, steps=300):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=30,
        horizon=3,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_control_worlds=5,
        slot_control_max_group=1,
        slot_growth_start_round=1,
    )
    bank = make_bank(mode)
    memory = VelocityMemory()
    if mode == "control":
        system = build_slot_growth_system(
            lambda value: RegimeGoalMass(seed=value), config,
            memory=memory, node_bank=bank, feature_map="rbf",
        )
    else:
        system = build_reference_q_system(
            lambda value: RegimeGoalMass(seed=value), config,
            memory=memory, node_bank=bank, feature_map="rbf",
            replay_size=1500, quadratic=True, lookahead=True,
        )
    history = system.run()
    return history, bank, system.last_growth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--modes", type=str, default="none,control,all",
    )
    args = parser.parse_args()
    seeds = (
        [args.seed] if args.seed >= 0 else list(range(args.seeds))
    )
    modes = [
        item.strip() for item in args.modes.split(",") if item.strip()
    ]
    for mode in modes:
        print("\n== %s ==" % mode)
        finals = []
        for seed in seeds:
            history, bank, growth = run(
                mode, seed=seed, rounds=args.rounds,
                steps=args.steps,
            )
            final = history[-1]
            finals.append(final)
            print(
                "  seed=%d return=%.2f pain=%.2f success=%.2f active=%s accepted=%s"
                % (
                    seed, final["mean_return"], final["pain_rate"],
                    final["success_rate"],
                    [node.id for node in bank.nodes],
                    growth.get("accepted"),
                )
            )
        print(
            "  mean return=%.2f pain=%.2f success=%.2f"
            % (
                np.mean([row["mean_return"] for row in finals]),
                np.mean([row["pain_rate"] for row in finals]),
                np.mean([row["success_rate"] for row in finals]),
            )
        )


if __name__ == "__main__":
    main()
