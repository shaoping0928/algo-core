"""Grow a fixed slot only when it carries unique state information.

CueWalk hides the cue at the choice frame.  A three-frame WindowMemory puts the
old cue frames in the later fixed slots; the newest-frame slot is a redundant
copy of the current observation.  Starting with only the current observation
active, the task is ambiguous.  The growth policy measures each inactive
slot's variance and its difference from every active slot, then activates the
unique older frames in two rounds.  A no-growth run and an all-active run are
included as references.

This is a structural/growth probe, not a default-stack change.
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
    CueWalk,
    SlotNodeBank,
    SystemConfig,
    WindowMemory,
    build_reference_system,
)


def make_bank(mode):
    if mode == "all":
        active = [0, 2, 3]
    else:
        active = [0]
    return SlotNodeBank(
        max_nodes=4,
        slot_dim=4,
        active=active,
        kinds=["observed", "latent", "latent", "latent"],
        names=["current", "history0", "history1", "history2"],
    )


def run(mode, seed=0, rounds=4, steps=400):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=3,
        horizon=2,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_growth=(mode in ("auto", "gate", "control")),
        slot_gate=(mode in ("gate", "control")),
        slot_gate_mode=(
            "control" if mode == "control" else "prediction"
        ),
    )
    bank = make_bank(mode)
    system = build_reference_system(
        lambda value: CueWalk(seed=value), config,
        memory=WindowMemory(4, history=3),
        quadratic=True,
        node_bank=bank,
    )
    history = []
    for round_index in range(rounds):
        transitions = system.collect_round()
        if mode in ("grow", "auto", "gate", "control") and round_index < 2:
            print(
                "round %d candidates: %s"
                % (round_index, bank.candidate_stats())
            )
            if mode == "grow":
                node = bank.grow_best(
                    min_count=20, min_variance=1e-4, min_diff=1e-4,
                )
            else:
                node = system.grow_slots(transitions)
            print(
                "round %d grown: %s"
                % (round_index, None if node is None else node.id)
            )
            if mode in ("gate", "control"):
                print(
                    "round %d gate: %s"
                    % (round_index, system.last_growth)
                )
        encoded = system.fit(transitions)
        metrics = system.evaluate(worlds=20)
        metrics["round"] = round_index
        history.append(metrics)
    return history, bank, encoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=1)
    args = parser.parse_args()
    for mode in ("none", "grow", "auto", "gate", "control", "all"):
        print("\n== %s==" % mode)
        finals = []
        bank = None
        for seed in range(args.seeds):
            history, bank, encoded = run(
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
        print("  layout:", bank.summary()["layout"])
        print("  active:", [node.id for node in bank.nodes])


if __name__ == "__main__":
    main()
