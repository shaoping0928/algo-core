"""Regime-slot growth on a clean contextual bandit.

The regime bit selects the correct action, but the initial SlotNodeBank has no
active node.  The raw regime coordinate is therefore masked to zero.  Growth
should activate the regime slot, after which the Q value can learn the
regime/action mapping.  This distinguishes a context slot from a history slot
without dense-reward control noise.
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
    RegimeBandit,
    SlotNodeBank,
    SystemConfig,
    build_reference_q_system,
    build_slot_growth_system,
)


def make_bank(mode):
    active = [0] if mode == "all" else []
    return SlotNodeBank(
        max_nodes=1,
        slot_dim=1,
        active=active,
        kinds=["observed"],
        names=["regime"],
    )


def run(mode, seed=0, rounds=3, steps=200):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=2,
        horizon=1,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_growth_min_count=20,
        slot_growth_min_variance=1e-4,
        slot_growth_min_diff=0.0,
        slot_growth_start_round=1,
        slot_control_worlds=10,
        slot_control_max_group=1,
    )
    bank = make_bank(mode)
    if mode == "control":
        system = build_slot_growth_system(
            lambda value: RegimeBandit(seed=value), config,
            node_bank=bank, feature_map="rbf", replay_size=1000,
        )
    else:
        system = build_reference_q_system(
            lambda value: RegimeBandit(seed=value), config,
            node_bank=bank, feature_map="rbf",
            replay_size=1000, quadratic=True, lookahead=True,
        )
    history = system.run()
    return history, bank, system.last_growth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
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
                "  seed=%d success=%.2f pain=%.2f return=%.2f active=%s accepted=%s"
                % (
                    seed, final["success_rate"], final["pain_rate"],
                    final["mean_return"],
                    [node.id for node in bank.nodes],
                    growth.get("accepted"),
                )
            )
        print(
            "  mean success=%.2f pain=%.2f return=%.2f"
            % (
                np.mean([row["success_rate"] for row in finals]),
                np.mean([row["pain_rate"] for row in finals]),
                np.mean([row["mean_return"] for row in finals]),
            )
        )


if __name__ == "__main__":
    main()
