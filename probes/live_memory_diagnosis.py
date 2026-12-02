"""Diagnose why the online stage memory does not help partially observed control.

Three questions, each answered by its own section:

  1. Does the stage boundary actually fire?  A stage only closes when one
     coordinate changes by ``threshold`` long-run standard deviations in a
     single frame.  Smooth control streams may never produce such a frame, in
     which case the memory vector is the entry state, the running mean and a
     block of zeros.
  2. Does the vector carry the missing information at all?  A linear readout
     from the augmented observation to the hidden velocities gives the ceiling:
     if the velocities are linearly recoverable, the information is present and
     the failure is downstream; if not, no readout can use it.
  3. What does the vector look like?  Width, nonzero fraction, per-dimension
     spread, and whether two memory sizes expose the same multiset of values
     (which would explain identical episode lengths exactly).

The probe is diagnostic only.  Hidden velocities are used as regression targets
and never enter any decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from live_stage_memory import LiveStageMemory, LiveStageMemoryEnvWrapper  # noqa: E402


def _factory(name, lag, cap):
    if name == "cartpole_pomdp":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap, partial=True)
    if name == "cartpole":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap)
    if name == "memory":
        from memory_env import make_memory_factory
        return make_memory_factory(cues=4, delay=3, lag=lag, cap=cap)
    raise ValueError(name)


def _rollout(factory, seed, cap, nodes, threshold, policy="random", pseed=7):
    env = factory(seed)
    wrapped = LiveStageMemoryEnvWrapper(env, recent_nodes=nodes, threshold=threshold)
    wrapped.reset()
    rng = np.random.RandomState(pseed)
    base, vec, scores, closed_counts, states = [], [], [], [], []
    actions = []
    boundary_steps = []
    while not getattr(env, "dead", False) and env.t < cap:
        base.append(np.asarray(env.obs(), dtype=np.float64).reshape(-1))
        vec.append(np.asarray(wrapped.obs(), dtype=np.float64).reshape(-1))
        closed_counts.append(len(wrapped._memory.closed))
        state = getattr(env, "state", None)
        states.append(
            np.zeros(0) if state is None
            else np.asarray(state, dtype=np.float64).reshape(-1).copy()
        )
        action = int(rng.randint(2)) if policy == "random" else 0
        actions.append(action)
        before = int(wrapped._memory.boundaries)
        wrapped.step(action)
        if int(wrapped._memory.boundaries) > before:
            boundary_steps.append(len(base) - 1)
        scores.append(float(wrapped._memory.last_score))
    hidden = None
    if hasattr(env, "state") and np.asarray(env.state).size >= 4:
        hidden = np.asarray(env.state, dtype=np.float64)
    return dict(
        base=np.asarray(base),
        vec=np.asarray(vec),
        scores=np.asarray(scores),
        closed=np.asarray(closed_counts),
        states=np.asarray(states),
        boundaries=int(wrapped._memory.boundaries),
        boundary_steps=boundary_steps,
        dim=int(wrapped._memory.dim),
        hidden=hidden,
        last_vec=np.asarray(wrapped.obs(), dtype=np.float64).reshape(-1),
    )


def _episodes(factory, seeds, cap, nodes, threshold, policy_seeds=(7, 8, 9)):
    out = []
    for index, seed in enumerate(seeds):
        for pseed in policy_seeds:
            out.append(_rollout(
                factory, seed, cap, nodes, threshold, pseed=pseed,
            ))
    return out


def _ridge_r2(xs, ys, alpha=1e-2):
    """Fit on the first two thirds of the episodes, score the last third."""
    split = max(int(round(2.0 / 3.0 * len(xs))), 1)
    xtr = np.concatenate(xs[:split]).astype(np.float64)
    xte = np.concatenate(xs[split:]).astype(np.float64)
    ytr = np.concatenate(ys[:split]).astype(np.float64)
    yte = np.concatenate(ys[split:]).astype(np.float64)
    if xtr.ndim == 1:
        xtr, xte = xtr[:, None], xte[:, None]
    mu, sd = xtr.mean(0), xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    xtr = (xtr - mu) / sd
    xte = (xte - mu) / sd
    Xb = np.c_[np.ones(len(xtr)), xtr]
    Xe = np.c_[np.ones(len(xte)), xte]
    gram = Xb.T @ Xb + alpha * np.eye(Xb.shape[1])
    weights = np.linalg.solve(gram, Xb.T @ ytr)
    pred = Xe @ weights
    ss_res = ((yte - pred) ** 2).sum(0)
    ss_tot = ((yte - yte.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def _boundary_section(factory, label, cap, nodes, threshold, seeds=(200, 201, 202)):
    episodes = _episodes(factory, seeds, cap, nodes, threshold)
    boundaries = [ep["boundaries"] for ep in episodes]
    scores = np.concatenate([ep["scores"] for ep in episodes])
    closed = [ep["closed"] for ep in episodes]
    print("[%s] episodes=%d cap=%d nodes=%d threshold=%.2f"
          % (label, len(episodes), cap, nodes, threshold))
    print("  boundaries per episode: %s (mean %.2f)"
          % (boundaries, float(np.mean(boundaries))))
    print("  closed nodes at the end: %s"
          % [int(c[-1]) if len(c) else 0 for c in closed])
    print("  boundary steps (first episode): %s"
          % episodes[0]["boundary_steps"][:8])
    if scores.size:
        quant = np.quantile(scores, [0.5, 0.9, 0.99, 1.0])
        print("  surprise score quantiles 50/90/99/max: %s"
              % np.round(quant, 3).tolist())
    return dict(
        label=label,
        boundaries=boundaries,
        closed_end=[int(c[-1]) if len(c) else 0 for c in closed],
        score_quantiles=np.round(
            np.quantile(scores, [0.5, 0.9, 0.99, 1.0]), 4,
        ).tolist() if scores.size else [],
    )


def _vector_section(factory, label, cap, threshold, seeds=(200,), pseed=7):
    small = _rollout(factory, seeds[0], cap, 2, threshold, pseed=pseed)
    large = _rollout(factory, seeds[0], cap, 4, threshold, pseed=pseed)
    for node, ep in ((2, small), (4, large)):
        vec = ep["vec"]
        spread = vec.std(0)
        nonzero = float(np.mean(np.abs(vec) > 1e-9))
        print("[%s] nodes=%d width=%d nonzero=%.2f active_dims=%d"
              % (label, node, vec.shape[1], nonzero, int((spread > 1e-9).sum())))
        top = np.argsort(-spread)[:6]
        print("  top-spread dims: %s"
              % [(int(i), round(float(spread[i]), 4)) for i in top])
    return dict(
        label=label,
        widths=[int(small["dim"]), int(large["dim"])],
        active_dims=[int((small["vec"].std(0) > 1e-9).sum()),
                     int((large["vec"].std(0) > 1e-9).sum())],
    )


def _max_corr(xs, ys):
    """Largest absolute Pearson correlation of any column with each target."""
    X = np.concatenate(xs).astype(np.float64)
    Y = np.concatenate(ys).astype(np.float64)
    best = [0.0] * Y.shape[1]
    for j in range(Y.shape[1]):
        if Y[:, j].std() < 1e-12:
            continue
        for i in range(X.shape[1]):
            if X[:, i].std() < 1e-12:
                continue
            value = abs(float(np.corrcoef(X[:, i], Y[:, j])[0, 1]))
            if np.isfinite(value):
                best[j] = max(best[j], value)
    return [round(value, 3) for value in best]


def _info_section(factory, label, cap, threshold, seeds=(200, 201, 202)):
    """Linear recoverability of the hidden velocities (diagnostic target)."""
    episodes = _episodes(factory, seeds, cap, 2, threshold)
    base = [ep["base"] for ep in episodes]
    mem = [ep["vec"] for ep in episodes]
    states = [ep["states"] for ep in episodes]
    if any(state.ndim != 2 or state.shape[1] < 4 for state in states):
        print("[%s] no hidden velocities to regress" % label)
        return dict(label=label)
    # Diagnostic targets only: x_dot and theta_dot, never fed to a decision.
    targets = [state[:, [1, 3]] for state in states]
    deltas = [np.vstack([
        np.zeros((1, ep.shape[1])), np.diff(ep, axis=0),
    ]) for ep in base]
    views = {
        "base": base,
        "memory": mem,
        "base+memory": [np.c_[b, m] for b, m in zip(base, mem)],
        "base+delta": [np.c_[b, d] for b, d in zip(base, deltas)],
        "delta": deltas,
    }
    found = {}
    for name, xs in views.items():
        r2 = _ridge_r2(xs, targets)
        found[name] = [round(float(value), 3) for value in r2]
        corr = _max_corr(xs, targets)
        print("[%s] R^2 for (x_dot, theta_dot) from %-12s: %s  max|r|: %s"
              % (label, name, found[name], corr))
    return dict(label=label, ridge_r2=found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="")
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=2.0)
    args = parser.parse_args()

    report = []
    for name, lag, cap in (
        ("cartpole_pomdp", 2, args.cap),
        ("cartpole", 2, args.cap),
        ("memory", 0, 120),
    ):
        factory = _factory(name, lag, cap)
        report.append(_boundary_section(
            factory, name, cap, 2, args.threshold,
        ))
        report.append(_vector_section(factory, name, cap, args.threshold))
        report.append(_info_section(
            factory, name, cap, args.threshold,
        ))

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("report -> %s" % args.json)


if __name__ == "__main__":
    main()
