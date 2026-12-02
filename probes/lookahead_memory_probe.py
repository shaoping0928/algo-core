"""Prototype: train the temporal memory on the look-ahead (smoothed) change.

The causal difference appended at frame ``t`` is ``obs_t - obs_{t-1}``, the
velocity of frame ``t-1``; a one-step-stale velocity is not enough for the
planner.  During *offline* collection the next observation is available, so the
row for frame ``t`` can carry ``obs_{t+1} - obs_t`` (the velocity of frame
``t``).  This probe patches the collected rows to that smoothed value, trains
the unchanged runtime, and evaluates with the causal value - the deployment
setting.  The patch is applied to data only; the deployed policy never sees a
future observation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

import trainer
from cartpole_env import make_cartpole_factory
from evaluator import evaluate
from live_memory_causal import GainDeltaView, _wrap


def _group(rows):
    """Split the stream into episodes at the done flag.

    ``collect`` may leave ``episode`` at zero for every row, so the flag is the
    reliable boundary; crossing it would compute a difference between two
    unrelated worlds.
    """
    episodes = []
    current = []
    for row in rows:
        current.append(row)
        if bool(row.get("done", False)):
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    return episodes


def patch_lookahead(rows, base_dim, gain=1.0):
    """Replace the temporal block with the change that leaves each frame."""
    out = []
    for sequence in _group(rows):
        for index, row in enumerate(sequence):
            obs = np.asarray(row["obs"], dtype=float).copy()
            nxt = np.asarray(row["next_obs"], dtype=float).copy()
            # The change that leaves frame ``t`` is the next observation minus
            # this one, which offline collection already holds.
            obs[base_dim:] = (nxt[:base_dim] - obs[:base_dim]) * gain
            # The unit clock's difference is constant while alive and drops at
            # termination, so its scale is unstable; freeze that coordinate.
            obs[base_dim + 2] = gain
            if index + 1 < len(sequence):
                follow = sequence[index + 1]
                nxt[base_dim:] = gain * (
                    np.asarray(follow["next_obs"], dtype=float)[:base_dim]
                    - np.asarray(follow["obs"], dtype=float)[:base_dim]
                )
                nxt[base_dim + 2] = gain
            else:
                # No following frame exists, so the smoothed target is not
                # observable; keep the causal value and let the world-model
                # fit skip terminal rows (world_drop_terminal).
                nxt[base_dim + 2] = gain
            # The last row keeps its causal block, which equals the smoothed
            # one there (there is no following frame to change into).
            out.append(dict(row, obs=obs, next_obs=nxt))
    return out, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-seeds", default="200-209")
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--base-dim", type=int, default=3)
    parser.add_argument("--gain", type=float, default=50.0)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--terminal-oracle", action="store_true",
                        help="diagnostic: take terminal targets from the "
                             "true-velocity stream")
    parser.add_argument("--mode", default="lookahead",
                        choices=("lookahead", "causal"))
    parser.add_argument("--eval-mode", default="causal",
                        choices=("causal", "oracle", "aligned_delayed"))
    args = parser.parse_args()

    low, high = args.eval_seeds.split("-") if "-" in args.eval_seeds else (
        args.eval_seeds, args.eval_seeds)
    eval_seeds = list(range(int(low), int(high) + 1))

    base = make_cartpole_factory(lag=args.lag, cap=args.cap, partial=True)
    delta = _wrap(base, lambda env: GainDeltaView(env, gain=args.gain))

    original = trainer.collect
    dropped = [0]
    oracle_rows = [None]

    if args.terminal_oracle:
        from live_memory_causal import OracleConstAppend
        oracle_factory = _wrap(base, OracleConstAppend)
        oracle_rows[0], _ = original(
            args.seed, args.steps, coverage=args.coverage,
            lag=args.lag, env_factory=oracle_factory,
        )

    def patched(seed, steps, **kwargs):
        rows, counts = original(seed, steps, **kwargs)
        if args.mode == "causal":
            return rows, counts
        rows, count = patch_lookahead(rows, args.base_dim, args.gain)
        if oracle_rows[0] is not None:
            source = oracle_rows[0]
            if len(source) == len(rows):
                for index, row in enumerate(rows):
                    if bool(row.get("done", False)):
                        row["next_obs"] = np.asarray(
                            source[index]["next_obs"], dtype=float,
                        ).copy()
        dropped[0] += count
        return rows, counts

    trainer.collect = patched
    try:
        world, agent = trainer.fit(
            args.seed, steps=args.steps, coverage=args.coverage, max_nodes=5000,
            epochs=5, lag=args.lag, env_factory=delta,
            world_drop_terminal=not args.terminal_oracle,
        )
    finally:
        trainer.collect = original

    eval_factory = delta
    if args.eval_mode == "oracle":
        from live_memory_causal import OracleConstAppend
        eval_factory = _wrap(base, OracleConstAppend)
    elif args.eval_mode == "aligned_delayed":
        from live_memory_causal import AlignedDeltaView, DelayedAction

        def aligned_delayed(seed, spacing=None, gravity=None, flap=None,
                            speed=None):
            return DelayedAction(AlignedDeltaView(base(seed)))

        eval_factory = aligned_delayed
    values = []
    for eval_seed in eval_seeds:
        value = evaluate(
            seed=0, world=world, agent=agent, cap=args.cap,
            horizon=args.horizon, lag=args.lag,
            env_seed=int(eval_seed) * 10000, decision="search",
            env_factory=eval_factory,
        )
        values.append(float(value[0] if isinstance(value, tuple) else value))
    print("%s dropped=%d mean=%.2f %s"
          % (args.mode, dropped[0], float(np.mean(values)),
             [round(v, 1) for v in values]))


if __name__ == "__main__":
    main()
