"""Why the stage bonus does not change the Q action on the 2000-frame run."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core" / "legacy" / "env"))
sys.path.insert(0, str(ROOT / "core" / "legacy" / "planning"))

from core.arch.stage_wire import (
    _action_gap,
    _drift_channels,
    _episode_rows,
    continuation_value,
    factor_lift,
)
from core.arch.types import State, advance_action_history
from probes.architecture_flappy_compare import (
    CAP,
    EVAL_SEEDS,
    TRAIN_FRAMES,
    connect_world,
    train_factory,
)
from core.arch import SystemConfig, build_reference_q_system


def main():
    system = build_reference_q_system(
        train_factory,
        SystemConfig(
            rounds=1, steps_per_round=TRAIN_FRAMES, max_episode_steps=TRAIN_FRAMES,
            horizon=1, epsilon=0.3, seed=0, stage_wiring=True,
        ),
        quadratic=True, ridge=1e-2, inner_iters=6, tau=0.4, feature_map="quadratic",
    )
    rows = system.collect_round()
    system.fit(rows)
    planner = system.planner
    grouped = _episode_rows(rows)
    width = int(np.asarray(rows[0].obs).reshape(-1).size)
    sample = np.vstack([np.asarray(row.obs, dtype=float).reshape(-1) for row in rows])
    threshold = np.median(sample, axis=0)
    drift = sorted(_drift_channels(grouped, width))
    returns = [
        sum(float(item.signal.dopamine) for item in items)
        for items in grouped.values()
    ]
    channels = []
    for index in range(width):
        known, lift = factor_lift(planner.visits, 0, index, min_episodes=2)
        gaps = [
            _action_gap(grouped, index, float(threshold[index]), step)
            for step in range(1, 7)
        ]
        channels.append({
            "index": index,
            "drift": index in drift,
            "known": known,
            "lift": lift,
            "best_gap": max(gaps),
            "best_offset": int(np.argmax(gaps) + 1),
            "threshold": float(threshold[index]),
        })
    bonus = planner._stage_bonus()
    factor_id = int(planner.demand.factor_ids[0])
    both = only_other = only_local = neither = 0
    gaps = []
    pred_deltas = []
    env = connect_world(train_factory(0).world)
    obs = env.reset()
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    planner.begin_episode()
    history = np.zeros(0)
    for _ in range(30):
        if env.world.env.dead:
            break
        state = system.state(obs, history)
        q = np.asarray(system.value.q_values(state), dtype=float)
        local = int(np.argmax(q))
        marks = []
        preds = []
        for action in (0, 1):
            nxt = state
            branch = history
            for _step in range(planner.effect_steps):
                nxt = system.world.predict(nxt, action, branch)
                branch = advance_action_history(branch, action)
            preds.append(float(nxt.as_array()[factor_id]))
            marks.append(factor_id in planner.read_factors(nxt))
        pred_deltas.append(abs(preds[1] - preds[0]))
        gap = abs(float(q[0] - q[1]))
        gaps.append(gap)
        rewarded = [index for index, mark in enumerate(marks) if mark]
        if len(rewarded) == 2:
            both += 1
        elif len(rewarded) == 1 and rewarded[0] == local:
            only_local += 1
        elif len(rewarded) == 1:
            only_other += 1
            if bonus <= gap:
                pass
        else:
            neither += 1
        action = local
        obs, _signal, _done = env.step(action)
        system.memory.update(obs)
        history = advance_action_history(history, action, system.config.max_history)
        if planner.demand is not None:
            planner.advance(planner.factors_in(obs))
    report = {
        "episodes": len(grouped),
        "median_return": float(np.median(returns)),
        "continuation": bonus,
        "mean_q_gap": float(np.mean(gaps)) if gaps else None,
        "max_q_gap": float(np.max(gaps)) if gaps else None,
        "mean_prediction_delta": float(np.mean(pred_deltas)) if pred_deltas else None,
        "bonus_on_both": both,
        "bonus_on_q_action": only_local,
        "bonus_on_other_action": only_other,
        "bonus_on_neither": neither,
        "steps_until_demand_cleared": both + only_local + only_other + neither,
        "channels": channels,
    }
    path = ROOT / "results" / "flappy_wire_diagnosis.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
