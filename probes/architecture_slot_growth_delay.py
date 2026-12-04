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


DELAY = 3
HISTORY = 5


def make_bank(mode):
    active = [0, 4, 5] if mode == "all" else [0]
    return SlotNodeBank(
        max_nodes=1 + HISTORY,
        slot_dim=4,
        active=active,
        kinds=["observed"] + ["latent"] * HISTORY,
        names=["current"] + [
            "history%d" % index for index in range(HISTORY)
        ],
    )


def run(mode, seed=0, rounds=4, steps=400):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=DELAY + 2,
        horizon=3,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_growth=(mode == "control"),
        slot_gate=(mode == "control"),
        slot_gate_mode="control",
        slot_control_worlds=5,
        slot_control_max_group=2,
    )
    bank = make_bank(mode)
    system = build_reference_system(
        lambda value: CueDelayWalk(seed=value, delay=DELAY), config,
        memory=WindowMemory(4, HISTORY),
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
    args = parser.parse_args()
    for mode in ("none", "control", "all"):
        print("\n== %s==" % mode)
        finals = []
        bank = None
        for seed in range(args.seeds):
            history, bank = run(
                mode, seed=seed, rounds=args.rounds,
                steps=args.steps,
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
