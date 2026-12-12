"""Check frozen 1/4/8-step forecasts on logged actions, without an environment.

Inputs are the existing stage_aligned_*_fixed.json arrays. Each row stores
action, demand, plan, cost, episode step, error, pain and pre-action observation.
The last post-state of each episode or training round is unavailable.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.arch.reference import RidgeWorldModel
from core.arch.types import State


def audit(rows, block=500):
    obs = np.asarray([r[7] for r in rows], dtype=float)
    actions = np.asarray([r[0] for r in rows])
    histories = [actions[i-min(r[4], 4):i][::-1] for i, r in enumerate(rows)]
    model = RidgeWorldModel(obs.shape[1], (0, 1), history_dim=4,
                            robust_mad=8, residual_width=obs.shape[1])
    train = []
    errors = {h: [] for h in (1, 4, 8)}
    for start in range(0, len(rows), block):
        if train:
            model.fit(train)
        stop = min(start + block, len(rows))
        for i in range(start, stop - 1):
            if rows[i][6] > .5 or rows[i+1][4] != rows[i][4] + 1:
                model.residual_bias.reset()
                continue
            train.append(SimpleNamespace(state=State(obs[i]), action=actions[i],
                                         next_state=State(obs[i+1]), history=histories[i]))
            if model.weights is None:
                continue
            # Fork only the predictor offset. Both follow the recorded actions.
            pred = np.tile(obs[i], (2, 1))
            frozen = model.residual_bias.offset.copy()
            for j in range(i, min(stop - 1, i + max(errors))):
                if rows[j][6] > .5 or rows[j+1][4] != rows[j][4] + 1:
                    break
                pred = model.predict_batch(pred, [actions[j]] * 2, [histories[j]] * 2)
                pred[0] -= frozen
                h = j - i + 1
                if h == 1:
                    first = pred[1].copy()
                if h in errors:
                    errors[h].append(np.sum((pred - obs[j+1]) ** 2, axis=1))
            model.residual_bias.observe(obs[i+1], first)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    report = {}
    for log in args.logs:
        errors = audit(json.loads(log.read_text(encoding="utf-8")))
        report[log.name] = {
            h: dict(n=len(values), raw=float(np.mean(values, axis=0)[0]),
                    corrected=float(np.mean(values, axis=0)[1]))
            for h, values in errors.items() if values
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
