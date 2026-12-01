"""Audit the memory compression tree and the multi-view transition kernel.

Two questions the control runner currently hides:

1. Is the predictive stage tree actually hierarchical, or just a flat set of
   roots?  (``max_level`` / ``merges`` / ``roots``.)
2. Does the multi-view kernel have support at long windows, or only one frame?
   (``unknown`` and ``supported_rows`` at windows 1/4/8/16.)

The audit fits the real trainer with ``stage_memory=True`` and queries the
fitted objects.  It does not edit a decision path.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests  # noqa: F401,E402
from trainer import fit  # noqa: E402


def _factory(name, lag, cap):
    if name == "mountaincar":
        from mountaincar_env import make_mountaincar_factory
        return make_mountaincar_factory(lag=lag, cap=cap)
    if name == "cartpole":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap)
    if name == "seq64":
        from symbolic_seq_env import make_symbolic_seq_factory
        return make_symbolic_seq_factory(vocab_size=64, lag=lag, cap=cap)
    raise ValueError("unsupported env %r" % name)


def _pending(history, lag):
    history = np.asarray(history, dtype=float).reshape(-1)
    return [int(round(float(value)))
            for value in history[1:int(lag) + 1][::-1]]


def _issued(rows, start, window):
    return [
        int(round(float(np.asarray(rows[start + offset]["history"])[0])))
        for offset in range(int(window))
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="mountaincar")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=200)
    parser.add_argument("--lag", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--starts", type=int, default=5)
    args = parser.parse_args()

    world, agent = fit(
        args.seed,
        steps=args.steps,
        coverage=0.1,
        max_nodes=args.max_nodes,
        epochs=args.epochs,
        lag=args.lag,
        env_factory=_factory(args.env, args.lag, args.cap),
        stage_memory=True,
    )
    tree = getattr(agent, "stage_tree", None)
    memory = getattr(agent, "stage_experience", None)
    resolver = getattr(agent, "stage_resolver", None)
    print("stage_tree:", tree.snapshot() if tree is not None else None)
    print("stage_memory:", memory.snapshot() if memory is not None else None)
    print("stage_resolver:", resolver.snapshot() if resolver is not None else None)

    multiview = getattr(agent, "multiview_transitions", None)
    if multiview is None:
        print("multiview: absent")
        return
    print("multiview rows=%d edges=%d radius=%.3f" % (
        multiview.training_rows, len(multiview.edges),
        multiview.state_radius,
    ))
    rows = getattr(agent, "milestone_training_rows", ())
    windows = [1, 4, 8, 16]
    if len(rows) < max(windows) + 2:
        print("not enough rows to query")
        return
    step = max(1, (len(rows) - max(windows) - 1) // max(1, args.starts))
    for index in range(args.starts):
        start = 1 + index * step
        start = min(start, len(rows) - max(windows) - 1)
        row = rows[start]
        try:
            snapshots = multiview.predict_views(
                agent,
                row["obs"],
                _pending(row["history"], args.lag),
                _issued(rows, start, max(windows)),
                windows=windows,
            )
        except Exception as exc:  # noqa: BLE001 - audit must report, not crash
            print("start %d query failed: %s" % (start, exc))
            continue
        summary = {
            window: (
                round(float(snapshot["unknown"]), 3),
                round(float(snapshot["terminal"]), 3),
                int(snapshot["supported_rows"]),
                len(snapshot["distribution"]),
            )
            for window, snapshot in snapshots.items()
        }
        print("start %4d obs=%s windows(unknown,terminal,support,targets)=%s"
              % (start, np.round(np.asarray(row["obs"])[:2], 2), summary))


if __name__ == "__main__":
    main()
