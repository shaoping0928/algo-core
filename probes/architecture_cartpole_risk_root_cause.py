"""Root-cause diagnosis for the CartPole forest risk head.

Prints, for a trained default system:

* the induced boundary rules and their soft margins;
* the risk wall along the cart position axis;
* planner cost components on a real failing trajectory;
* the 1-step pain target and the discounted terminal-pain target at the same
  states, so target lead time and model output can be compared directly.

The learner only uses terminal pain; these labels are diagnostic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.arch.types import advance_action_history
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_cartpole_risk_calibration import _train

ROOT = Path(__file__).resolve().parents[1]
CAP = 500
FRAMES = 2000
ROUNDS = 4


def _build(seed, risk_target="horizon", risk_model="forest", risk_weight=100.0):
    def factory(env_seed):
        return connect_world(
            DelayedCartPole(seed=env_seed, lag=0, cap=CAP),
            action_space=(0, 1), lag=0,
        )

    config = SystemConfig(
        rounds=ROUNDS, steps_per_round=FRAMES // ROUNDS,
        max_episode_steps=CAP, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05,
        max_history=0, replay_size=FRAMES, seed=int(seed),
    )
    return build_search_system(
        factory, config,
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=float(risk_weight),
        sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target=risk_target, td_iters=0, td_damping=1.0,
        risk_model=risk_model,
    )


def _replay_failure(system, world):
    env = system.env_factory(10_000 + int(world))
    obs = np.asarray(env.reset(), dtype=float)
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    system._begin_stage_demand()
    history = np.zeros(0, dtype=float)
    rows = []
    for step in range(CAP):
        state = system.state(obs, history)
        action = int(system.policy.act(state, history=history))
        plan = getattr(system.policy, "last_plan", None)
        components = dict(plan.components) if plan is not None else {}
        next_obs, signal, done = env.step(action)
        next_obs = np.asarray(next_obs, dtype=float)
        next_history = advance_action_history(
            history, action, system.config.max_history,
        )
        system.memory.update(next_obs)
        system._advance_stage_demand(next_obs)
        # The field is trained on the successor state; score that state so the
        # recorded risk and the trajectory targets are aligned.
        next_state = system.state(next_obs, next_history)
        risk, value = system.value.intensities(next_state)
        rows.append({
            "step": step,
            "x": float(next_obs[0]),
            "x_dot": float(next_obs[1]),
            "theta": float(next_obs[2]),
            "risk": float(risk),
            "value": float(value),
            "pain": float(signal.pain),
            "components": components,
        })
        obs = next_obs
        history = next_history
        if done or float(signal.pain) > 0.5:
            break
    return rows


def _targets(rows, gamma):
    pains = np.asarray([row["pain"] for row in rows], dtype=float)
    discounted = np.zeros(len(pains), dtype=float)
    running = 0.0
    for index in range(len(pains) - 1, -1, -1):
        running = pains[index] + gamma * running
        discounted[index] = running
    return pains, discounted


def run_seed(job):
    seed, risk_target, risk_model, risk_weight = job
    system = _build(seed, risk_target, risk_model, risk_weight)
    _train(system, FRAMES, ROUNDS)
    value = system.value
    rules = (
        [rule.text() for rule in value._boundary_rules.rules_]
        if value._boundary_rules is not None else []
    )
    margins = (
        None if value._boundary_rules is None
        else np.asarray(value._boundary_rules._coord_margins).tolist()
        if value._boundary_rules._coord_margins is not None else None
    )
    report = {
        "seed": int(seed),
        "risk_model": value.risk_model,
        "risk_target": value.effective_risk_target,
        "configured_risk_target": value.risk_target,
        "risk_weight": float(risk_weight),
        "pain_horizon": int(value.pain_horizon),
        "precursor_weight": float(value.precursor_weight),
        "boundary_rules": rules,
        "rule_margins": margins,
        "pain_forest_present": value._pain_packed is not None,
        "precursor_forest_present": value._pre_packed is not None,
        "risk_wall": [],
        "trajectory": [],
    }
    grid = np.linspace(-2.5, 2.5, 51)
    grid_states = np.asarray(
        [[x, 0.0, 0.0, 0.0] for x in grid], dtype=float,
    )
    wall = system.value.predict_batch(grid_states)[0]
    report["risk_wall"] = [
        {"x": float(x), "risk": float(risk)}
        for x, risk in zip(grid, wall)
    ]

    chosen = None
    for world in range(20):
        rows = _replay_failure(system, world)
        if rows and rows[-1]["pain"] > 0.5 and len(rows) > 30:
            chosen = (world, rows)
            break
    if chosen is None:
        return report
    world, rows = chosen
    pains, discounted = _targets(rows, float(value.pain_gamma))
    total = len(rows)
    planner = getattr(system.policy, "planner", None)
    risk_weight_eff = float(getattr(planner, "risk_weight", risk_weight))
    sum_pain_weight_eff = float(getattr(planner, "sum_pain_weight", 0.5))
    value_weight_eff = float(getattr(planner, "value_weight", 0.01))
    report["planner_weights"] = {
        "risk_weight": risk_weight_eff,
        "sum_pain_weight": sum_pain_weight_eff,
        "value_weight": value_weight_eff,
    }
    report["world"] = int(world)
    report["steps"] = int(total)
    for row in rows:
        step = int(row["step"])
        if step not in (10, 50, 90, 120, 150, total - 20, total - 10, total - 1):
            continue
        components = row["components"]
        risk_term = risk_weight_eff * (
            float(components.get("max_pain", 0.0))
            + sum_pain_weight_eff * float(components.get("sum_pain", 0.0))
        )
        value_term = value_weight_eff * float(components.get("sum_value", 0.0))
        report["trajectory"].append({
            "step": step,
            "x": row["x"],
            "x_dot": row["x_dot"],
            "risk": row["risk"],
            "value": row["value"],
            "target_horizon1": float(pains[step]),
            "target_discounted": float(discounted[step]),
            "max_pain": float(components.get("max_pain", 0.0)),
            "sum_pain": float(components.get("sum_pain", 0.0)),
            "sum_value": float(components.get("sum_value", 0.0)),
            "risk_term": float(risk_term),
            "value_term": float(value_term),
            "risk_value_ratio": float(
                risk_term / max(abs(value_term), 1e-12)
            ),
        })
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--risk-target", default="horizon")
    parser.add_argument("--risk-model", default="forest")
    parser.add_argument("--risk-weight", type=float, default=100.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    jobs = [
        (seed, args.risk_target, args.risk_model, args.risk_weight)
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
        reports = list(pool.map(run_seed, jobs))
    for report in reports:
        print(json.dumps(report, indent=2))
    path = Path(args.out) if args.out else (
        ROOT / "results" / "cartpole_risk_root_cause.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(reports, indent=2), encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
