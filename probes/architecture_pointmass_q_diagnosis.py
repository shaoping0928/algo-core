"""Record fitted-Q scale and feature support across PointMassGoal rounds.

This is a mechanism diagnostic, not an optimization benchmark. It uses the
same no-growth/control/all-active configurations as the independent goal
screen, but intercepts only the main model's per-round fit to record sampled
actions, fitted Q values, Bellman targets, and RBF support on training rows.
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
from core.arch.loop import System  # noqa: E402
from core.arch.types import State  # noqa: E402


def _capture_round_fit(system, rows) -> dict:
    model = system.value
    actions = np.asarray([int(row.action) for row in rows], dtype=int)
    action_index = {action: i for i, action in enumerate(model.action_space)}
    action_ids = np.asarray([action_index[int(action)] for action in actions])
    q = np.asarray([model.q_values(row.state) for row in rows])
    q_taken = q[np.arange(len(rows)), action_ids]
    next_max = np.asarray([
        np.max(model.q_values(row.next_state)) for row in rows
    ])
    reward = np.asarray([
        float(row.signal.dopamine)
        - model.risk_weight * float(row.signal.pain)
        + model.goal_bonus * float(
            row.signal.done and row.signal.dopamine > 0.5
        )
        for row in rows
    ])
    done = np.asarray([bool(row.signal.done) for row in rows])
    target = reward + np.where(done, 0.0, model.gamma * next_max)
    world_error = np.asarray([
        model_state_error
        for model_state_error in (
            system.world.predict(row.state, int(row.action), np.zeros(0)).as_array()
            - row.next_state.as_array()
            for row in rows
        )
    ])

    support = []
    feature_map = model.feature_map
    if feature_map is not None and getattr(feature_map, "centers", None) is not None:
        for row in rows:
            design = model._state_design(row.state).reshape(-1)
            support.append(float(np.max(design[:-1])))

    quantiles = lambda values: [
        float(np.quantile(values, 0.5)),
        float(np.quantile(values, 0.9)),
        float(np.max(np.abs(values))),
    ]
    counts = np.bincount(action_ids, minlength=len(action_index))
    return {
        "training_rows": int(len(rows)),
        "action_counts": counts.astype(int).tolist(),
        "q_taken_median_p90_max_abs": quantiles(q_taken),
        "bellman_target_median_p90_max_abs": quantiles(target),
        "max_next_q": float(np.max(next_max)),
        "world_position_error_median_p90_max_abs": [
            float(np.median(np.abs(world_error[:, 0]))),
            float(np.quantile(np.abs(world_error[:, 0]), 0.9)),
            float(np.max(np.abs(world_error[:, 0]))),
        ],
        "reward_min_max": [float(np.min(reward)), float(np.max(reward))],
        "rbf_support_p10_median": (
            [float(np.quantile(support, 0.1)), float(np.median(support))]
            if support else None
        ),
    }


def _counterfactual_trace(system, seed: int) -> dict:
    """Trace one evaluation world and compare every action one step ahead."""
    env = system.env_factory(seed)
    obs = np.asarray(env.reset(), dtype=float)
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    history = np.zeros(0, dtype=float)
    trace = []
    for step in range(system.config.max_episode_steps):
        state = system.state(obs, history)
        q_values = np.asarray(system.value.q_values(state), dtype=float)
        selected = int(system.policy.act(state, history=history))
        alternatives = []
        for action in system.action_space:
            imagined = system.world.predict(state, int(action), history)
            branch = copy.deepcopy(env)
            next_obs, signal, done = branch.step(int(action))
            done = bool(done or signal.done)
            next_obs = np.asarray(next_obs, dtype=float)
            next_history = np.concatenate([[float(action)], history])[
                :system.config.max_history
            ]
            branch_memory = copy.deepcopy(system.memory)
            branch_memory.update(next_obs, signal)
            vector = np.concatenate([
                np.asarray(next_obs, dtype=float).reshape(-1),
                np.asarray(branch_memory.vector(), dtype=float).reshape(-1),
            ])
            if system.node_bank is not None and vector.size < system.node_bank.dim:
                vector = np.pad(
                    vector, (0, int(system.node_bank.dim) - vector.size),
                )
            branch_state = system._annotate(State(vector))
            learned_next = np.asarray(
                system.value.q_values(branch_state), dtype=float,
            )
            reward = float(signal.dopamine) - (
                system.value.risk_weight * float(signal.pain)
            )
            target = reward + (
                0.0 if done else system.value.gamma * float(np.max(learned_next))
            )
            alternatives.append({
                "action": int(action),
                "q_now": float(q_values[
                    list(system.action_space).index(int(action))
                ]),
                "world_predicted_position": float(imagined.as_array()[0]),
                "actual_next_position": float(next_obs[0]),
                "actual_next_velocity": float(branch.v),
                "dopamine": float(signal.dopamine),
                "pain": float(signal.pain),
                "done": done,
                "learned_one_step_target": float(target),
            })

        branch = copy.deepcopy(env)
        next_obs, signal, done = branch.step(selected)
        done = bool(done or signal.done)
        trace.append({
            "step": step,
            "position": float(env.p),
            "hidden_velocity_diagnostic_only": float(env.v),
            "memory_recent_to_old": np.asarray(
                system.memory.vector(), dtype=float,
            ).tolist(),
            "q_by_action": q_values.astype(float).tolist(),
            "q_greedy_action": int(system.action_space[
                int(np.argmax(q_values))
            ]),
            "policy_action": selected,
            "alternatives": alternatives,
            "selected_result": {
                "next_position": float(next_obs[0]),
                "next_velocity": float(branch.v),
                "dopamine": float(signal.dopamine),
                "pain": float(signal.pain),
                "done": done,
            },
        })
        env = branch
        if done:
            break
        system.memory.update(np.asarray(next_obs, dtype=float), signal)
        history = np.concatenate([[float(selected)], history])[
            :system.config.max_history
        ]
        obs = np.asarray(next_obs, dtype=float)
    return {"seed": int(seed), "steps": len(trace), "trace": trace}


def diagnose(seed: int = 1, worlds: int = 50, seed_base: int = 41_000) -> dict:
    report = {
        "training_seed": int(seed),
        "confirmation_worlds": int(worlds),
        "confirmation_seed_base": int(seed_base),
        "modes": {},
    }
    for mode in ("none", "control", "all"):
        system, bank = _system("pointmass_goal", mode, seed)
        records = []
        target_system_id = id(system)
        original_fit = System.fit

        def capture(current, transitions, _original=original_fit):
            result = _original(current, transitions)
            if id(current) == target_system_id:
                records.append(_capture_round_fit(current, result))
            return result

        System.fit = capture
        try:
            history = system.run()
        finally:
            System.fit = original_fit
        evaluation = system.evaluate(
            worlds=worlds, seed_base=seed_base, details=False,
        )
        report["modes"][mode] = {
            "rounds": records,
            "training_history": history,
            "final_evaluation": evaluation,
            "active_slots": [int(node.id) for node in bank.nodes],
            "trajectory": _counterfactual_trace(system, seed_base),
            "growth_summary": {
                key: system.last_growth.get(key)
                for key in (
                    "accepted", "rejected", "reason", "evaluated_groups",
                    "prediction_rejected", "control_rejected",
                )
                if key in system.last_growth
            },
        }
        print(
            "%s: final success=%.3f pain=%.3f, round max |Q|=%s"
            % (
                mode,
                evaluation["success_rate"],
                evaluation["pain_rate"],
                [round_data["q_taken_median_p90_max_abs"][2]
                 for round_data in records],
            ),
            flush=True,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--worlds", type=int, default=50)
    parser.add_argument("--seed-base", type=int, default=41_000)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_pointmass_q_diagnosis.json",
    )
    args = parser.parse_args()
    report = diagnose(args.seed, args.worlds, args.seed_base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
