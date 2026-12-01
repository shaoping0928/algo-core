"""Check whether the stage value can rank frame-level planner candidates.

The stage tree is a stage-level object, but the chained planner calls
``stage_value`` on candidate states inside a chunk.  If most calls see a
constant value, the tree cannot change the selected action no matter how good
its long-range successor model is.

Usage:
    python probes/stage_value_candidacy.py --env mountaincar --steps 5000
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402
from evaluator import evaluate  # noqa: E402
from substrate_nodes import make_stage_chain_value  # noqa: E402
from trainer import fit  # noqa: E402


def _factory(name, lag, cap):
    if name == "mountaincar":
        from mountaincar_env import make_mountaincar_factory
        return make_mountaincar_factory(lag=lag, cap=cap)
    if name == "cartpole":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap)
    raise ValueError("unsupported env %r" % name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="mountaincar")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=200)
    parser.add_argument("--horizon-stages", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--weight", type=float, default=0.5)
    args = parser.parse_args()

    factory = _factory(args.env, args.lag, args.cap)
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=args.lag, env_factory=factory, stage_memory=True,
    )
    base = make_stage_chain_value(
        agent, lag=args.lag, horizon_stages=args.horizon_stages,
        gamma=args.gamma,
    )
    records = []

    def wrapped(states, sequences):
        values = base(states, sequences)
        records.append((
            len(values),
            float(np.min(values)),
            float(np.max(values)),
            len(np.unique(np.round(values, 6))),
        ))
        return values

    frames, _actions, _rows = evaluate(
        args.seed, world, agent, cap=args.cap, horizon=20, lag=args.lag,
        decision="chained", chain_chunk_size=2, chain_hops=5,
        chain_beam_width=4, chain_max_hops=5, chain_wide_beam_width=6,
        stage_value=wrapped, stage_value_weight=args.weight,
        env_factory=factory, env_seed=args.eval_seed,
    )
    variable = sum(1 for record in records if record[3] > 1)
    print("frames=%d calls=%d variable=%d (%.1f%%)" % (
        frames, len(records), variable,
        100.0 * variable / max(1, len(records)),
    ))
    if records:
        print("first calls (n,min,max,unique):", records[:8])
        minima = [record[1] for record in records]
        maxima = [record[2] for record in records]
        print("global min/max: %.4f / %.4f" % (min(minima), max(maxima)))


if __name__ == "__main__":
    main()
