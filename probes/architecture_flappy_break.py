"""Locate where the survival factor stops being an action effect."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core" / "legacy" / "env"))
sys.path.insert(0, str(ROOT / "core" / "legacy" / "planning"))

from core.arch import SystemConfig, build_reference_q_system
from probes.architecture_flappy_compare import TRAIN_FRAMES, train_factory


def remaining(rows, pos, offset):
    future = pos + offset
    if future >= len(rows):
        return None
    return len(rows) - future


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
    by_ep = {}
    for row in rows:
        by_ep.setdefault(int(row.episode), []).append(row)
    buckets = {
        "gap_above": {0: [], 1: []},
        "gap_below": {0: [], 1: []},
        "all": {0: [], 1: []},
    }
    dy_after = {0: [], 1: []}
    state_when = {"gap_above": {0: [], 1: []}, "gap_below": {0: [], 1: []}}
    for items in by_ep.values():
        ordered = sorted(items, key=lambda row: int(row.step))
        for pos, row in enumerate(ordered):
            obs = np.asarray(row.obs, dtype=float).reshape(-1)
            life = remaining(ordered, pos, 3)
            if life is None:
                continue
            action = int(row.action)
            future = np.asarray(ordered[pos + 3].obs, dtype=float).reshape(-1)
            dy_after[action].append(float(future[5] - obs[5]))
            buckets["all"][action].append(life)
            if obs[3] > 0.02:
                buckets["gap_above"][action].append(life)
                state_when["gap_above"][action].append(obs[:4].tolist())
            elif obs[3] < -0.02:
                buckets["gap_below"][action].append(life)
                state_when["gap_below"][action].append(obs[:4].tolist())

    def pack(group):
        out = {}
        for action, values in group.items():
            out[str(action)] = {
                "n": len(values),
                "mean_life": None if not values else float(np.mean(values)),
            }
        return out

    report = {
        "episodes": len(by_ep),
        "life_after_3_frames": {name: pack(group) for name, group in buckets.items()},
        "state_at_decision": {
            side: {
                str(action): None if not np.asarray(values).size else
                np.mean(np.asarray(values), axis=0).tolist()
                for action, values in group.items()
            }
            for side, group in state_when.items()
        },
        "channel5_change_after_3": {
            str(action): {
                "n": len(values),
                "mean": None if not values else float(np.mean(values)),
            }
            for action, values in dy_after.items()
        },
    }
    path = ROOT / "results" / "flappy_wire_break.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
