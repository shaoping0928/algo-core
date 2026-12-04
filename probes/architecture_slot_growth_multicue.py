"""Group-size scaling on a multi-cue parity task.

Three cue bits appear one frame apart, then the agent chooses a side.  The
reward is the parity of all three cues, so the value must retain cue frames
across the choice and one more step.  With a five-frame WindowMemory the
required history slots are 2..5; group=2 should be insufficient while group=4
can discover the whole set.  This is a structural group-scale probe.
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
    MultiCueWalk,
    SlotNodeBank,
    SystemConfig,
    WindowMemory,
    build_reference_system,
    build_slot_growth_system,
)


CUES = 3
HISTORY = CUES + 2


def make_bank(mode):
    active = [0, 2, 3, 4, 5] if mode == "all" else [0]
    return SlotNodeBank(
        max_nodes=1 + HISTORY,
        slot_dim=CUES + 2,
        active=active,
        kinds=["observed"] + ["latent"] * HISTORY,
    )


def run(mode, seed=0, rounds=3, steps=400, max_group=2,
        builder="mc"):
    config = SystemConfig(
        rounds=rounds,
        steps_per_round=steps,
        max_episode_steps=CUES + 2,
        horizon=3,
        epsilon=0.3,
        epsilon_decay=0.5,
        seed=seed,
        slot_growth=(mode == "control"),
        slot_growth_start_round=1,
        slot_gate=(mode == "control"),
        slot_gate_mode="control",
        slot_control_worlds=5,
        slot_control_max_group=max_group,
    )
    bank = make_bank(mode)
    if builder == "q":
        system = build_slot_growth_system(
            lambda value: MultiCueWalk(seed=value, cues=CUES),
            config,
            memory=WindowMemory(CUES + 2, HISTORY),
            quadratic=True,
            lookahead=True,
            feature_map="rbf",
            replay_size=2000,
            node_bank=bank,
        )
    else:
        system = build_reference_system(
            lambda value: MultiCueWalk(seed=value, cues=CUES), config,
            memory=WindowMemory(CUES + 2, HISTORY),
            quadratic=True,
            node_bank=bank,
        )
    history = []
    replay = []
    for round_index in range(rounds):
        transitions = system.collect_round()
        replay.extend(transitions)
        replay = replay[-2000:]
        if mode == "control" and 1 <= round_index < 2:
            node = system.grow_slots(replay)
            print(
                "round %d grown=%s accepted=%s"
                % (
                    round_index,
                    None if node is None else [n.id for n in bank.nodes],
                    system.last_growth.get("accepted"),
                )
            )
        system.fit(replay)
        metrics = system.evaluate(worlds=20)
        metrics["round"] = round_index
        history.append(metrics)
    return history, bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--max-group", type=int, default=2)
    parser.add_argument("--builder", type=str, default="mc")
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
        print("\n== %s group=%d==" % (mode, args.max_group))
        finals = []
        bank = None
        for seed in seeds:
            history, bank = run(
                mode, seed=seed, rounds=args.rounds,
                steps=args.steps, max_group=args.max_group,
                builder=args.builder,
            )
            final = history[-1]
            finals.append(final)
            print(
                "  seed=%d success=%.2f pain=%.2f return=%.2f active=%s"
                % (
                    seed, final["success_rate"], final["pain_rate"],
                    final["mean_return"],
                    [node.id for node in bank.nodes],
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
