"""Independent-world confirmation for the fixed-slot growth probes.

The candidate gate and training-loop metrics use their own seed ranges.  This
runner evaluates each trained policy on a third, untouched range and writes a
machine-readable report for paired comparison across seeds.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    CueDelayWalk,
    CueWalk,
    MultiCueWalk,
    RegimeBandit,
    PointMassGoal,
    SlotNodeBank,
    SystemConfig,
    WindowMemory,
    build_reference_q_system,
    build_reference_system,
    build_slot_growth_system,
)


def _system(task: str, mode: str, seed: int):
    control = mode == "control"
    all_active = mode == "all"
    if task == "cue":
        config = SystemConfig(
            rounds=4, steps_per_round=400, max_episode_steps=3,
            horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            slot_growth=control, slot_gate=control,
            slot_gate_mode="control",
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=4,
            active=[0, 2, 3] if all_active else [0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        return build_reference_system(
            lambda value: CueWalk(seed=value), config,
            memory=WindowMemory(4, history=3), quadratic=True,
            node_bank=bank,
        ), bank

    if task == "delay5":
        config = SystemConfig(
            rounds=4, steps_per_round=400, max_episode_steps=7,
            horizon=3, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            slot_growth=control, slot_gate=control,
            slot_gate_mode="control", slot_control_worlds=5,
            slot_control_max_group=2,
        )
        bank = SlotNodeBank(
            max_nodes=8, slot_dim=4,
            active=[0, 6, 7] if all_active else [0],
            kinds=["observed"] + ["latent"] * 7,
        )
        return build_reference_system(
            lambda value: CueDelayWalk(seed=value, delay=5), config,
            memory=WindowMemory(4, history=7), quadratic=True,
            node_bank=bank,
        ), bank

    if task == "multicue":
        config = SystemConfig(
            rounds=3, steps_per_round=400, max_episode_steps=5,
            horizon=3, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            slot_growth=control, slot_growth_start_round=1,
            slot_gate=control, slot_gate_mode="control",
            slot_control_worlds=5, slot_control_max_group=4,
        )
        bank = SlotNodeBank(
            max_nodes=6, slot_dim=5,
            active=[0, 2, 3, 4, 5] if all_active else [0],
            kinds=["observed"] + ["latent"] * 5,
        )
        factory = lambda value: MultiCueWalk(seed=value, cues=3)
        kwargs = dict(
            memory=WindowMemory(5, history=5), quadratic=True,
            lookahead=True, feature_map="rbf", replay_size=2000,
            node_bank=bank,
        )
        if control:
            system = build_slot_growth_system(factory, config, **kwargs)
        else:
            system = build_reference_q_system(factory, config, **kwargs)
        return system, bank

    if task == "regime":
        config = SystemConfig(
            rounds=3, steps_per_round=200, max_episode_steps=2,
            horizon=1, epsilon=0.3, epsilon_decay=0.5, seed=seed,
            slot_growth_min_count=20,
            slot_growth_min_variance=1e-4,
            slot_growth_start_round=1, slot_control_worlds=10,
            slot_control_max_group=1,
        )
        bank = SlotNodeBank(
            max_nodes=1, slot_dim=1,
            active=[0] if all_active else [], kinds=["observed"],
        )
        factory = lambda value: RegimeBandit(seed=value)
        kwargs = dict(
            node_bank=bank, feature_map="rbf", replay_size=1000,
            quadratic=True, lookahead=True,
        )
        if control:
            system = build_slot_growth_system(factory, config, **kwargs)
        else:
            system = build_reference_q_system(factory, config, **kwargs)
        return system, bank

    if task == "pointmass_goal":
        config = SystemConfig(
            rounds=6, steps_per_round=3000, max_episode_steps=50,
            horizon=3, epsilon=0.4, epsilon_decay=0.6, seed=seed,
            slot_growth=control, slot_growth_start_round=1,
            slot_gate=control, slot_gate_mode="control",
            slot_control_worlds=10, slot_control_max_group=2,
            slot_control_min_return=0.01,
        )
        bank = SlotNodeBank(
            max_nodes=4, slot_dim=1,
            active=[0, 1, 2, 3] if all_active else [0],
            kinds=["observed", "latent", "latent", "latent"],
        )
        factory = lambda value: PointMassGoal(seed=value, cap=50)
        kwargs = dict(
            memory=WindowMemory(1, history=3), quadratic=True,
            lookahead=True, feature_map="rbf", replay_size=4000,
            node_bank=bank,
        )
        if control:
            system = build_slot_growth_system(factory, config, **kwargs)
        else:
            system = build_reference_q_system(factory, config, **kwargs)
        return system, bank

    raise ValueError("unknown task: %s" % task)


def confirm(
    tasks: list[str], seeds: int, worlds: int, seed_base: int,
) -> dict:
    report = {
        "training_seeds": list(range(seeds)),
        "selection_seed_base": 20_000,
        "routine_eval_seed_base": 10_000,
        "confirmation_seed_base": int(seed_base),
        "confirmation_worlds_per_seed": int(worlds),
        "tasks": {},
    }
    for task in tasks:
        task_rows = {}
        modes = ("none", "control", "all")
        for mode in modes:
            rows = []
            for seed in range(seeds):
                system, bank = _system(task, mode, seed)
                with contextlib.redirect_stdout(io.StringIO()):
                    system.run()
                metrics = system.evaluate(
                    worlds=worlds,
                    seed_base=seed_base + seed * worlds,
                )
                rows.append({
                    "training_seed": seed,
                    "success_rate": float(metrics["success_rate"]),
                    "pain_rate": float(metrics["pain_rate"]),
                    "mean_return": float(metrics["mean_return"]),
                    "active_slots": [int(node.id) for node in bank.nodes],
                    "selected_slots": system.last_growth.get("accepted"),
                })
                print(
                    "confirmed task=%s mode=%s train_seed=%d eval_seeds=%d..%d"
                    % (
                        task, mode, seed,
                        seed_base + seed * worlds,
                        seed_base + (seed + 1) * worlds - 1,
                    ),
                    flush=True,
                )
            task_rows[mode] = {
                "rows": rows,
                "mean_success_rate": float(np.mean([
                    row["success_rate"] for row in rows
                ])),
                "mean_pain_rate": float(np.mean([
                    row["pain_rate"] for row in rows
                ])),
                "mean_return": float(np.mean([
                    row["mean_return"] for row in rows
                ])),
            }
        task_rows["paired_control_vs_none"] = {
            "success_wins": int(sum(
                c["success_rate"] > n["success_rate"]
                for c, n in zip(
                    task_rows["control"]["rows"],
                    task_rows["none"]["rows"],
                )
            )),
            "success_ties": int(sum(
                c["success_rate"] == n["success_rate"]
                for c, n in zip(
                    task_rows["control"]["rows"],
                    task_rows["none"]["rows"],
                )
            )),
            "success_losses": int(sum(
                c["success_rate"] < n["success_rate"]
                for c, n in zip(
                    task_rows["control"]["rows"],
                    task_rows["none"]["rows"],
                )
            )),
        }
        report["tasks"][task] = task_rows
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", default="cue,delay5,multicue,regime",
    )
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=30_000)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_slot_growth_confirmation.json",
    )
    args = parser.parse_args()
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    report = confirm(tasks, args.seeds, args.worlds, args.seed_base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    for task, values in report["tasks"].items():
        gate = values["control"]
        print(
            "%s none=%.3f control=%.3f all=%.3f wins/ties/losses=%d/%d/%d"
            % (
                task,
                values["none"]["mean_success_rate"],
                gate["mean_success_rate"],
                values["all"]["mean_success_rate"],
                values["paired_control_vs_none"]["success_wins"],
                values["paired_control_vs_none"]["success_ties"],
                values["paired_control_vs_none"]["success_losses"],
            )
        )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
