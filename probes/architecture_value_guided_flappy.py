"""Read-only value/risk-guided Flappy action probe.

This is not wired into the default stack.  It trains the generic compressor and
self-supervised outcome head on replay data, then uses one-step predicted value
minus terminal risk to choose between flap/no-flap on held-out Flappy seeds.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import (
    ContextualPredictiveState,
    ContextualPredictiveStateConfig,
    OutcomeHead,
    OutcomeHeadConfig,
    PredictiveStateConfig,
)
from core.legacy.env.flappy import Flappy
from probes.architecture_highlevel_transition import _collect_bridge

SEEDS = tuple(range(200, 210))
CAP = 2000
RISK_WEIGHTS = (0.0, 5.0, 20.0, 50.0)


def _encode(compressor, obs):
    return compressor.model_.encode(np.asarray(obs, dtype=float)[None, :])[0]


def _score(compressor, outcome, obs, action, risk_weight, horizon=5):
    next_obs = compressor.rollout(np.asarray(obs, dtype=float), [action])
    latent = _encode(compressor, next_obs)
    value = float(outcome.predict_value(latent[None, :])[0, 0])
    risk = float(outcome.predict_risk(latent[None, :], horizon)[0])
    return value - risk_weight * risk


def _evaluate(policy):
    frames = []
    for seed in SEEDS:
        env = Flappy(seed, max_t=CAP)
        env.reset()
        obs = env.obs()
        steps = 0
        while not env.dead and steps < CAP:
            action = int(policy(obs))
            obs, _reward, done = env.step(action)
            steps += 1
            if done:
                break
        frames.append(steps)
    return {
        "mean": float(np.mean(frames)),
        "median": float(np.median(frames)),
        "min": int(np.min(frames)),
        "max": int(np.max(frames)),
        "frames": [int(item) for item in frames],
    }


def main():
    _bridge, replay = _collect_bridge(min_cut_gap=2)
    states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    actions = np.asarray([int(row.action) for row in replay])
    episodes = np.asarray([int(row.episode) for row in replay])
    feedback = np.asarray([float(row.signal.dopamine) for row in replay])
    terminal = np.asarray([
        1.0 if (bool(row.signal.done) or float(row.signal.pain) > 0.5) else 0.0
        for row in replay
    ])

    compressor = ContextualPredictiveState(
        ContextualPredictiveStateConfig(
            predictive=PredictiveStateConfig(
                horizons=(1, 5, 10, 20),
                max_dim=10,
                val_fraction=0.2,
                seed=0,
            ),
            val_fraction=0.2,
            seed=0,
            try_events=False,
        ),
    ).fit(states, actions, episodes)
    latent = compressor.encode(states, actions, episodes)
    outcome = OutcomeHead(OutcomeHeadConfig(
        gamma=0.99,
        risk_horizons=(1, 5, 10, 20),
        logistic_steps=30,
        feature_mode="quadratic",
    )).fit(latent, feedback, episodes, terminal)

    print(
        "compressor strides=%s dim=%d"
        % (
            compressor.diagnostics()["chosen_strides"],
            compressor.diagnostics()["model"]["dim"],
        ),
        flush=True,
    )
    if compressor.diagnostics()["chosen_strides"]:
        raise SystemExit(
            "this probe expects the compressor to select a Markov state"
        )
    random_rng = np.random.RandomState(123)
    results = {
        "scripted": _evaluate(lambda obs: 1 if obs[3] > 0.02 else 0),
        "zero": _evaluate(lambda obs: 0),
        "random": _evaluate(lambda obs: int(random_rng.randint(2))),
    }
    for weight in RISK_WEIGHTS:
        policy = lambda obs, weight=weight: int(np.argmax([
            _score(compressor, outcome, obs, action, weight)
            for action in (0, 1)
        ]))
        results["risk_%.1f" % weight] = _evaluate(policy)
        print(
            "risk_weight=%.1f mean=%.1f median=%.1f frames=%s"
            % (
                weight, results["risk_%.1f" % weight]["mean"],
                results["risk_%.1f" % weight]["median"],
                results["risk_%.1f" % weight]["frames"],
            ),
            flush=True,
        )
    for name in ("scripted", "zero", "random"):
        print(
            "%s mean=%.1f median=%.1f frames=%s"
            % (
                name, results[name]["mean"], results[name]["median"],
                results[name]["frames"],
            ),
            flush=True,
        )
    out = ROOT / "results" / "value_guided_flappy.json"
    out.write_text(json.dumps({
        "compressor": compressor.diagnostics(),
        "outcome": outcome.diagnostics(),
        "results": results,
    }, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
