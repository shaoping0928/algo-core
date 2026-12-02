"""Two-pass state observer: fit a world model, then train on its velocity estimate.

Pass 1 collects with the lagged-difference adapter and fits the linear world
model.  Pass 2 recollects with the observer adapter, which asks that world model
for the one-step prediction of the temporal block (the current velocity) and
writes it into the observation.  The runtime is then fitted on the observer
features and scored with the same observer.

The world model is used only to produce an observation coordinate; no task
constant or hidden state is read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from cartpole_env import make_cartpole_factory
from evaluator import evaluate
from live_memory_causal import DeltaView, ObserverView, _wrap
from trainer import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-seeds", default="200-209")
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()

    low, high = args.eval_seeds.split("-") if "-" in args.eval_seeds else (
        args.eval_seeds, args.eval_seeds)
    eval_seeds = list(range(int(low), int(high) + 1))

    base = make_cartpole_factory(lag=args.lag, cap=args.cap, partial=True)
    delta = _wrap(base, DeltaView)

    world1, _agent1 = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=args.lag, env_factory=delta,
    )

    def observer_factory(seed, spacing=None, gravity=None, flap=None,
                         speed=None, _delta=delta, _world=world1):
        inner = _delta(seed)
        dim = int(np.asarray(inner.env.obs()).size)
        return ObserverView(inner, _world, args.lag, dim)

    world2, agent2 = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=args.lag, env_factory=observer_factory,
    )

    def score(factory):
        values = []
        for eval_seed in eval_seeds:
            value = evaluate(
                seed=0, world=world2, agent=agent2, cap=args.cap,
                horizon=args.horizon, lag=args.lag,
                env_seed=int(eval_seed) * 10000, decision="search",
                env_factory=factory,
            )
            values.append(float(value[0] if isinstance(value, tuple) else value))
        return values

    natural = score(delta)
    observed = score(observer_factory)
    print("natural  mean=%.2f %s" % (np.mean(natural), [round(v, 1) for v in natural]))
    print("observer mean=%.2f %s" % (np.mean(observed), [round(v, 1) for v in observed]))


if __name__ == "__main__":
    main()
