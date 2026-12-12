"""Compare forecasts on one live stream; only the patched planner acts."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system
from probes.architecture_flappy_compare import train_factory


def run(seed, rounds=6, steps=1000):
    cfg = SystemConfig(rounds=rounds, steps_per_round=steps, max_episode_steps=2000,
                       horizon=8, gamma=.98, epsilon=.25, epsilon_decay=.65,
                       min_epsilon=.05, seed=seed, replay_size=steps*rounds, experience_tree=True)
    system = build_search_system(train_factory, cfg, beam_width=64, stage_search=True,
                                 stage_bonus_weight=.05, transition_patches=True)
    history, reports = [], []
    model = system.world
    for i in range(rounds):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        snapshot = deepcopy(model.patches)
        rows = system.collect_round(steps)
        frames = system.experience_tree.frames[-steps:]
        report = dict(round=i, shifts=sum(f.after[2] > f.before[2] for f in frames))
        if model.weights is not None:
            # Both forecasts use the same pre-fit weights and committed actions.
            x = np.stack([f.before for f in frames])
            a = np.array([f.action for f in frames])
            y = np.stack([f.after for f in frames])
            original = model._matmul(model._features(x, a, [r.history for r in rows]), model.weights)
            actual = np.stack([f.prediction for f in frames])
            bank = model.patches
            # Reconstruct decisions with pre-step credit, not the round's final credit.
            checked = original.copy()
            for j, frame in enumerate(frames):
                snapshot.apply(x[j:j+1], a[j:j+1], checked[j:j+1])
                snapshot.observe((frame.episode, frame.step), x[j:j+1], a[j], actual[j], y[j])
            assert snapshot.evidence == bank.evidence
            np.testing.assert_allclose(checked, actual, atol=1e-6)
            active = np.any(checked != original, axis=1)
            report.update(rules=[asdict(r) for r in bank.rules],
                          evidence=[asdict(bank.evidence[r]) for r in bank.rules],
                          graph=bank.graph.snapshot(bank.graph.roots),
                          baseline=float(np.mean((original-y)**2)),
                          deployed=float(np.mean((checked-y)**2)),
                          events=[dict(frame=int(i*steps+j), episode=frames[j].episode,
                                       step=frames[j].step, changed=np.flatnonzero(
                                           original[j] != checked[j]).tolist(),
                                       before=x[j].tolist(), observed=y[j].tolist(),
                                       baseline=original[j].tolist(), deployed=actual[j].tolist())
                                  for j in np.flatnonzero(active | (y[:, 2] > x[:, 2]))])
        reports.append(report)
        history.extend(rows)
        system.fit(history)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.seed), indent=2, allow_nan=False), encoding="utf8")
