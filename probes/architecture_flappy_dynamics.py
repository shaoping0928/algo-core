"""Does the one-step world model see the flap that actually moves the bird?"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core" / "legacy" / "env"))
sys.path.insert(0, str(ROOT / "core" / "legacy" / "planning"))

from core.arch import RidgeWorldModel, State, SystemConfig, build_reference_q_system
from probes.architecture_flappy_compare import TRAIN_FRAMES, train_factory


def main():
    system = build_reference_q_system(
        train_factory,
        SystemConfig(
            rounds=1, steps_per_round=TRAIN_FRAMES, max_episode_steps=TRAIN_FRAMES,
            horizon=1, epsilon=0.3, seed=0,
        ),
        quadratic=True, ridge=1e-2, inner_iters=6, tau=0.4, feature_map="quadratic",
    )
    rows = system.collect_round()
    system.fit(rows)
    by_ep = {}
    for row in rows:
        by_ep.setdefault(int(row.episode), []).append(row)
    issued = []
    acting = []
    vy_now = []
    vy_next = []
    pred_gap = []
    abs_err = []
    for items in by_ep.values():
        ordered = sorted(items, key=lambda row: int(row.step))
        for pos, row in enumerate(ordered):
            if pos < 3:
                continue
            obs = np.asarray(row.obs, dtype=float).reshape(-1)
            nxt = np.asarray(row.next_obs, dtype=float).reshape(-1)
            state = system.state(obs, row.history)
            pred0 = system.world.predict(state, 0, row.history).as_array()
            pred1 = system.world.predict(state, 1, row.history).as_array()
            pred_gap.append(float(pred1[1] - pred0[1]))
            chosen = system.world.predict(state, int(row.action), row.history).as_array()
            abs_err.append(abs(float(chosen[1] - nxt[1])))
            issued.append(int(row.action))
            acting.append(int(ordered[pos - 3].action))
            vy_now.append(float(obs[1]))
            vy_next.append(float(nxt[1]))
    issued = np.asarray(issued)
    acting = np.asarray(acting)
    vy_next = np.asarray(vy_next)
    vy_now = np.asarray(vy_now)
    report = {
        "pairs": int(len(vy_next)),
        "one_step_vy_abs_error": float(np.mean(abs_err)),
        "predicted_flap_minus_idle_vy": float(np.mean(pred_gap)),
        "actual_next_vy_if_action_just_issued": {
            "idle": float(np.mean(vy_next[issued == 0])),
            "flap": float(np.mean(vy_next[issued == 1])),
        },
        "actual_next_vy_if_action_issued_3_frames_ago": {
            "idle": float(np.mean(vy_next[acting == 0])),
            "flap": float(np.mean(vy_next[acting == 1])),
        },
        "actual_vy_change_if_action_issued_3_frames_ago": {
            "idle": float(np.mean((vy_next - vy_now)[acting == 0])),
            "flap": float(np.mean((vy_next - vy_now)[acting == 1])),
        },
        "history_used_by_world_predict": bool(getattr(system.world, "history_dim", 0)),
        "predicted_vy_when_flap_is_three_frames_back": None,
    }
    idle_hist = np.zeros(int(getattr(system.world, "history_dim", 0) or 4))
    flap_hist = idle_hist.copy()
    if flap_hist.size > 2:
        flap_hist[2] = 1.0
    sample = system.state(np.asarray(rows[10].obs, dtype=float), idle_hist)
    report["predicted_vy_when_flap_is_three_frames_back"] = {
        "idle": float(system.world.predict(sample, 0, idle_hist).as_array()[1]),
        "flap": float(system.world.predict(sample, 0, flap_hist).as_array()[1]),
    }
    path = ROOT / "results" / "flappy_dynamics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
