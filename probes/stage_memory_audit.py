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


def _stage_distribution(tree, key):
    """Successor outcome distribution for one realized stage key."""
    node = tree.node_for(key)
    if node is None:
        return None
    profile = tree.profiles.get(node)
    if profile is None or profile.count <= 0:
        return None
    total = float(sum(profile.outcomes.values()))
    if total <= 0.0:
        return None
    return (
        {outcome: count / total for outcome, count in profile.outcomes.items()},
        total,
    )


def _stage_horizon(tree, key, horizon):
    """Compose the tree's stage-successor profiles to ``horizon`` stages."""
    frontier = {key: 1.0}
    unknown = 0.0
    terminal = 0.0
    support = 0.0
    for _ in range(int(horizon)):
        following = {}
        for current, mass in frontier.items():
            distribution = _stage_distribution(tree, current)
            if distribution is None:
                unknown += mass
                continue
            outcomes, total = distribution
            support += mass * total
            for (next_key, is_terminal, censored), probability in outcomes.items():
                moved = mass * probability
                if is_terminal:
                    terminal += moved
                elif next_key is None or censored:
                    unknown += moved
                else:
                    following[next_key] = following.get(next_key, 0.0) + moved
        frontier = following
        if not frontier:
            break
    return unknown, terminal, support, len(frontier)


def _print_stage_chains(tree, episodes, horizons, starts):
    keys = []
    for episode in episodes:
        stages = list(episode)
        for stage in stages:
            if stage.key:
                keys.append(tuple(stage.key))
                break
        if len(keys) >= starts:
            break
    for key in keys:
        summary = {}
        for horizon in horizons:
            unknown, terminal, support, paths = _stage_horizon(
                tree, key, horizon,
            )
            summary[horizon] = (
                round(unknown, 3), round(terminal, 3),
                round(support, 1), paths,
            )
        print("stage start %s horizons(unknown,terminal,support,paths)=%s"
              % (key, summary))


def _coarse_node_map(agent, level="root"):
    """Map prototype nodes to a coarse token (stage type or tree root)."""
    tree = getattr(agent, "stage_tree", None)
    resolver = getattr(agent, "stage_resolver", None)
    if resolver is None:
        return None
    if level == "root" and tree is None:
        return None
    scales = np.asarray(agent.scales, dtype=float)
    mapping = {}
    for index, node_id in enumerate(getattr(agent, "_prototype_ids", ())):
        raw = np.asarray(agent._prototype_matrix[index], dtype=float) * scales
        observation = raw[:int(agent.obs_dim)]
        pending = raw[int(agent.obs_dim):]
        resolved = resolver.resolve(agent, observation, pending)
        if resolved.get("status") != "supported":
            continue
        if level == "stage":
            mapping[str(node_id)] = "stage:" + str(resolved["key"])
            continue
        chain = tree.chain(resolved["key"])
        root = "base" if not chain else str(chain[-1])
        mapping[str(node_id)] = "root:" + root
    return mapping


def _print_queries(label, model, agent, rows, lag, starts, windows):
    print("%s: rows=%d edges=%d radius=%.3f" % (
        label, model.training_rows, len(model.edges), model.state_radius,
    ))
    if len(rows) < max(windows) + 2:
        print("  not enough rows to query")
        return
    step = max(1, (len(rows) - max(windows) - 1) // max(1, starts))
    for index in range(starts):
        start = 1 + index * step
        start = min(start, len(rows) - max(windows) - 1)
        row = rows[start]
        try:
            snapshots = model.predict_views(
                agent,
                row["obs"],
                _pending(row["history"], lag),
                _issued(rows, start, max(windows)),
                windows=windows,
            )
        except Exception as exc:  # noqa: BLE001 - audit must report, not crash
            print("  start %d query failed: %s" % (start, exc))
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
        print("  start %4d windows(unknown,terminal,support,targets)=%s"
              % (start, summary))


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
    parser.add_argument("--root-kernel", action="store_true",
                        help="also fit the kernel over predictive-tree roots")
    parser.add_argument("--kernel-level", choices=("root", "stage"),
                        default="root",
                        help="coarse token for --root-kernel")
    parser.add_argument("--stage-chain", action="store_true",
                        help="compose the predictive tree's stage successors")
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
    if args.stage_chain and tree is not None and memory is not None:
        _print_stage_chains(
            tree, getattr(memory, "episodes", ()), [1, 4, 8, 16],
            args.starts,
        )

    multiview = getattr(agent, "multiview_transitions", None)
    if multiview is None:
        print("multiview: absent")
        return
    rows = getattr(agent, "milestone_training_rows", ())
    windows = [1, 4, 8, 16]
    _print_queries(
        "multiview", multiview, agent, rows, args.lag, args.starts, windows,
    )
    if args.root_kernel:
        from multiview_transitions import MultiViewTransitionModel
        mapping = _coarse_node_map(agent, args.kernel_level)
        if not mapping:
            print("multiview/%s: no supported node map" % args.kernel_level)
        else:
            root_model = MultiViewTransitionModel.fit_rows(
                rows, agent, lag=args.lag, node_map=mapping,
            )
            _print_queries(
                "multiview/%s" % args.kernel_level, root_model, agent, rows,
                args.lag, args.starts, windows,
            )


if __name__ == "__main__":
    main()
