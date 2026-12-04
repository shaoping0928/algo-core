"""Slot growth on a longer delayed-cue task.

CueDelayWalk hides the cue for three frames before the side choice.  With a
five-frame WindowMemory, the cue has moved to older history slots by the choice
frame; a single slot is not enough.  The control gate can accept a complementary
pair of history slots, while the no-growth run stays ambiguous.  This is the
second task for the fixed-slot growth check.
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
    CueDelayWalk,
    SlotNodeBank,
    SystemConfig,
    WindowMemory,
    build_reference_system,
)


def make_bank(mode, delay):
    history = delay + 2
    active = [0, delay + 1, delay + 2] if mode == "all" else [0]
    return SlotNodeBank(
        max_nodes=1 + history,
        slot_dim=4,
        active=active,
        kinds=["observed"] + ["latent"] * history,
        names=["current"] + [
            "history%d" % index for index in range(history)
        ],
    )


def run(mode, seed=0, rounds=4, steps=400, delay=3, max_group=2):
    history = delay + 2
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=delay + 2,
        horizon=3,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_growth=(mode == "control"),
        slot_gate=(mode == "control"),
        slot_gate_mode="control",
        slot_control_worlds=5,
        slot_control_max_group=max_group,
    )
    bank = make_bank(mode, delay)
    system = build_reference_system(
        lambda value: CueDelayWalk(seed=value, delay=delay), config,
        memory=WindowMemory(4, history),
        quadratic=True,
        node_bank=bank,
    )
    history = []
    for round_index in range(rounds):
        transitions = system.collect_round()
        if mode == "control" and round_index < 2:
            node = system.grow_slots(transitions)
            print(
                "round %d grown=%s accepted=%s"
                % (
                    round_index,
                    None if node is None else [n.id for n in bank.nodes],
                    system.last_growth.get("accepted"),
                )
            )
        system.fit(transitions)
        metrics = system.evaluate(worlds=20)
        metrics["round"] = round_index
        history.append(metrics)
    return history, bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--delay", type=int, default=3)
    parser.add_argument("--max-group", type=int, default=2)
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
        print("\n== %s delay=%d==" % (mode, args.delay))
        finals = []
        bank = None
        for seed in seeds:
            history, bank = run(
                mode, seed=seed, rounds=args.rounds,
                steps=args.steps, delay=args.delay,
                max_group=args.max_group,
            )
            final = history[-1]
            finals.append(final)
            print(
                "  seed=%d success=%.2f pain=%.2f return=%.2f"
                % (
                    seed, final["success_rate"], final["pain_rate"],
                    final["mean_return"],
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
        print("  active:", [node.id for node in bank.nodes])


if __name__ == "__main__":
    main()
