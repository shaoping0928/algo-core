"""Audit state-transition quality and pain-to-action wiring.

All policy variants use the same fully active state representation. This keeps
the risk ablation separate from slot selection. World-model scores use random
states from held-out worlds and evaluate all actions counterfactually.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from probes.architecture_slot_growth_confirmation import _system  # noqa: E402
from core.arch.types import State  # noqa: E402


RISK_VARIANTS = {
    "default": (0.0, 0.0, 1.1),
    "q_pain": (1.0, 0.0, 1.1),
    "planner_pain": (0.0, 1.0, 0.5),
    "q_and_planner_pain": (1.0, 1.0, 0.5),
}


def _actual_next_state(system, memory, next_obs, next_history) -> State:
    encoded = system.encoder.encode(next_obs, next_history).as_array()
    belief = np.asarray(memory.vector(), dtype=float).reshape(-1)
    vector = np.concatenate([encoded, belief]) if belief.size else encoded
    if system.node_bank is not None and vector.size < system.node_bank.dim:
        vector = np.pad(vector, (0, int(system.node_bank.dim) - vector.size))
    return system._annotate(State(vector))


def heldout_world_calibration(system, worlds=30, seed_base=60_000):
    errors = []
    rank_matches = 0
    pair_matches = 0
    pair_total = 0
    states_seen = 0
    for world_index in range(int(worlds)):
        env = system.env_factory(int(seed_base) + world_index)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        history = np.zeros(0, dtype=float)
        rng = np.random.RandomState(int(seed_base) + world_index + 1_000_003)
        for _ in range(system.config.max_episode_steps):
            state = system.state(obs, history)
            predicted_positions = []
            actual_positions = []
            for action in system.action_space:
                predicted = system.world.predict(state, int(action), history)
                branch = copy.deepcopy(env)
                next_obs, signal, done = branch.step(int(action))
                next_obs = np.asarray(next_obs, dtype=float)
                next_history = np.concatenate(
                    [[float(action)], history],
                )[:system.config.max_history]
                memory = copy.deepcopy(system.memory)
                memory.update(next_obs, signal)
                actual = _actual_next_state(
                    system, memory, next_obs, next_history,
                )
                width = min(predicted.dim, actual.dim)
                errors.append(
                    np.abs(predicted.as_array()[:width]
                           - actual.as_array()[:width])
                )
                predicted_positions.append(float(predicted.as_array()[0]))
                actual_positions.append(float(actual.as_array()[0]))
            predicted_order = np.argsort(predicted_positions)
            actual_order = np.argsort(actual_positions)
            rank_matches += int(np.array_equal(predicted_order, actual_order))
            for first in range(len(system.action_space)):
                for second in range(first + 1, len(system.action_space)):
                    predicted_delta = (
                        predicted_positions[first] - predicted_positions[second]
                    )
                    actual_delta = (
                        actual_positions[first] - actual_positions[second]
                    )
                    if abs(actual_delta) > 1e-10:
                        pair_total += 1
                        pair_matches += int(predicted_delta * actual_delta > 0)
            states_seen += 1

            action = int(rng.choice(system.action_space))
            next_obs, signal, done = env.step(action)
            next_obs = np.asarray(next_obs, dtype=float)
            if done or signal.done:
                break
            next_history = np.concatenate(
                [[float(action)], history],
            )[:system.config.max_history]
            system.memory.update(next_obs, signal)
            history = next_history
            obs = next_obs

    matrix = np.stack(errors)
    names = ["position", "memory_latest", "memory_previous", "memory_oldest"]
    coordinate = {}
    for index, name in enumerate(names[:matrix.shape[1]]):
        values = matrix[:, index]
        coordinate[name] = {
            "mae": float(np.mean(values)),
            "p50": float(np.quantile(values, 0.5)),
            "p90": float(np.quantile(values, 0.9)),
        }
    return {
        "worlds": int(worlds),
        "seed_base": int(seed_base),
        "states": int(states_seen),
        "counterfactual_state_action_rows": int(len(errors)),
        "coordinate_abs_error": coordinate,
        "all_action_position_order_accuracy": (
            float(rank_matches / max(states_seen, 1))
        ),
        "pairwise_position_action_order_accuracy": (
            float(pair_matches / max(pair_total, 1))
        ),
    }


def audit(seeds=3, worlds=50, eval_seed_base=50_000,
          calibration_worlds=30, calibration_seed_base=60_000):
    report = {
        "training_seeds": list(range(int(seeds))),
        "evaluation_worlds_per_seed": int(worlds),
        "evaluation_seed_base": int(eval_seed_base),
        "calibration_worlds": int(calibration_worlds),
        "calibration_seed_base": int(calibration_seed_base),
        "risk_variants": {},
    }
    for variant, (q_risk, planner_risk, veto) in RISK_VARIANTS.items():
        seed_rows = []
        for seed in range(int(seeds)):
            system, bank = _system("pointmass_goal", "all", seed)
            system.value.risk_weight = q_risk
            if hasattr(system.planner, "risk_weight"):
                system.planner.risk_weight = planner_risk
                system.planner.veto_threshold = veto
            history = system.run()
            metrics = system.evaluate(
                worlds=worlds,
                seed_base=eval_seed_base + seed * worlds,
            )
            row = {
                "training_seed": int(seed),
                "success_rate": float(metrics["success_rate"]),
                "pain_rate": float(metrics["pain_rate"]),
                "mean_return": float(metrics["mean_return"]),
                "mean_steps": float(metrics["mean_steps"]),
                "active_slots": [int(node.id) for node in bank.nodes],
                "last_training_round": history[-1],
            }
            if variant == "default":
                row["heldout_world_calibration"] = heldout_world_calibration(
                    system, calibration_worlds,
                    calibration_seed_base + seed * calibration_worlds,
                )
            seed_rows.append(row)
            print(
                "variant=%s seed=%d success=%.3f pain=%.3f return=%.3f"
                % (
                    variant, seed, row["success_rate"], row["pain_rate"],
                    row["mean_return"],
                ),
                flush=True,
            )
        report["risk_variants"][variant] = {
            "q_risk_weight": q_risk,
            "planner_risk_weight": planner_risk,
            "pain_veto_threshold": veto,
            "rows": seed_rows,
            "mean_success_rate": float(np.mean([
                row["success_rate"] for row in seed_rows
            ])),
            "mean_pain_rate": float(np.mean([
                row["pain_rate"] for row in seed_rows
            ])),
            "mean_return": float(np.mean([
                row["mean_return"] for row in seed_rows
            ])),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--worlds", type=int, default=50)
    parser.add_argument("--eval-seed-base", type=int, default=50_000)
    parser.add_argument("--calibration-worlds", type=int, default=30)
    parser.add_argument("--calibration-seed-base", type=int, default=60_000)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_pointmass_wiring_audit.json",
    )
    args = parser.parse_args()
    report = audit(
        args.seeds, args.worlds, args.eval_seed_base,
        args.calibration_worlds, args.calibration_seed_base,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    for name, values in report["risk_variants"].items():
        print(
            "%s: success=%.3f pain=%.3f return=%.3f"
            % (
                name, values["mean_success_rate"], values["mean_pain_rate"],
                values["mean_return"],
            )
        )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
