"""Compare risk targets on identical CartPole states.

The current risk head uses a terminal/discounted pain target combined with a
forest and boundary rules.  This probe holds the state distribution fixed and
compares:

* the current learned risk field;
* a ridge model trained on discounted future terminal pain;
* ridge models trained on direct n-step future-pain labels.

No hand-designed stage features are used; the n-step labels are diagnostic
targets generated only from terminal pain.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from probes.architecture_history_risk_diagnosis import (
    _auc,
    _build,
    _collect,
    _future_pain,
    _ridge_fit,
    _standardize,
    _train,
)

ROOT = Path(__file__).resolve().parents[1]


def _discounted_pain(pain, episodes, gamma=0.99):
    output = np.zeros(len(pain), dtype=float)
    for episode in np.unique(episodes):
        indices = np.flatnonzero(episodes == episode)
        values = pain[indices]
        future = 0.0
        for position in range(len(indices) - 1, -1, -1):
            output[indices[position]] = future
            future = float(values[position]) + float(gamma) * future
    return output


def run_seed(seed, frames=2000, rounds=4, worlds=20):
    system = _build(seed)
    _train(system, frames, rounds)
    states, actions, episodes, risks, values, pains = _collect(system, worlds)
    unique_episodes = sorted(set(int(ep) for ep in episodes))
    train_count = max(1, int(round(len(unique_episodes) * 0.7)))
    train_episodes = set(unique_episodes[:train_count])
    train_mask = np.asarray([int(ep) in train_episodes for ep in episodes])
    test_mask = ~train_mask
    report = {
        "seed": int(seed),
        "steps": int(len(states)),
        "test_steps": int(test_mask.sum()),
        "targets": {},
    }
    discounted = _discounted_pain(pains, episodes, gamma=0.99)
    state_train = states[train_mask]
    state_test = states[test_mask]
    state_train, state_test = _standardize(state_train, state_test)
    terminal_weights = _ridge_fit(state_train, discounted[train_mask])
    for horizon in (10, 20, 50):
        labels = _future_pain(pains, episodes, horizon)
        y_train = labels[train_mask].astype(float)
        y_test = labels[test_mask].astype(bool)
        nstep_weights = _ridge_fit(state_train, y_train)
        report["targets"][str(horizon)] = {
            "positives_test": int(y_test.sum()),
            "current_risk": float(_auc(risks[test_mask], y_test)),
            "ridge_terminal_discounted": float(
                _auc(state_test @ terminal_weights, y_test)
            ),
            "ridge_nstep": float(_auc(state_test @ nstep_weights, y_test)),
            "discounted_mean_test": float(discounted[test_mask].mean()),
        }
    return report


def _run_job(payload):
    seed, frames, rounds, worlds = payload
    return run_seed(seed, frames, rounds, worlds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    payloads = [
        (seed, args.frames, args.rounds, args.worlds) for seed in seeds
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(seeds))) as pool:
        for report in pool.map(_run_job, payloads):
            reports.append(report)
            print("seed=%d steps=%d test=%d" % (
                report["seed"], report["steps"], report["test_steps"],
            ), flush=True)
            for horizon, row in report["targets"].items():
                print(
                    "  h=%s current=%.3f ridge_terminal=%.3f ridge_nstep=%.3f"
                    % (
                        horizon, row["current_risk"],
                        row["ridge_terminal_discounted"], row["ridge_nstep"],
                    ),
                    flush=True,
                )
    summary = {}
    for horizon in ("10", "20", "50"):
        summary[horizon] = {
            key: float(np.mean([
                report["targets"][horizon][key] for report in reports
            ]))
            for key in ("current_risk", "ridge_terminal_discounted", "ridge_nstep")
        }
    print("SUMMARY")
    print(json.dumps(summary, indent=2))
    path = Path(args.out) if args.out else ROOT / "results" / "risk_target_diagnosis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reports": reports, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % path)


if __name__ == "__main__":
    main()
