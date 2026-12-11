"""Read-only audit of transition-level prediction errors on frozen checkpoints.

This probe never fits or mutates the loaded system.  It runs deterministic
policy rollouts and records, for each transition, the pre-fit prediction errors
of the value/risk heads and (when available) the world model.  The goal is to
check whether high-error transitions precede terminal failures before wiring a
prediction-failure memory into training.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from core.arch.loop import _with_terminal_signal
from core.arch.types import advance_action_history


def _load_system(path: Path):
    # Checkpoints produced by the oscillation probe were pickled in a spawned
    # worker; expose that module name before unpickling.  Some pickles refer to
    # factories as ``__main__._flappy_factory`` because the training script was
    # executed as a module, so mirror those names onto this probe's __main__.
    import probes.architecture_oscillation_50r as probe

    sys.modules.setdefault("__mp_main__", probe)
    main = sys.modules.get("__main__")
    if main is not None and main is not probe:
        for name in (
            "_cartpole_factory", "_flappy_factory", "_pendulum_factory",
            "_cartpole_lag2_factory", "FACTORIES", "CAPS",
        ):
            if hasattr(probe, name) and not hasattr(main, name):
                setattr(main, name, getattr(probe, name))
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # Average ranks for ties.
    sorted_scores = scores[order]
    start = 0
    for end in range(1, len(sorted_scores) + 1):
        if end == len(sorted_scores) or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _summarize(rows: list[dict], key: str) -> dict:
    scores = np.asarray([float(row[key]) for row in rows], dtype=float)
    labels = np.asarray([bool(row["pre_failure"]) for row in rows], dtype=bool)
    out: dict = {
        "mean": float(np.mean(scores)) if len(scores) else 0.0,
        "p90": float(np.percentile(scores, 90)) if len(scores) else 0.0,
        "max": float(np.max(scores)) if len(scores) else 0.0,
        "pre_failure_count": int(labels.sum()),
    }
    if labels.any():
        out["pre_failure_mean"] = float(np.mean(scores[labels]))
        out["other_mean"] = float(np.mean(scores[~labels])) if (~labels).any() else 0.0
        out["auroc"] = _auroc(scores, labels)
        k = max(int(round(0.10 * len(scores))), 1)
        top = np.argsort(scores)[-k:]
        out["top10_precision"] = float(np.mean(labels[top]))
    else:
        out["pre_failure_mean"] = 0.0
        out["other_mean"] = float(np.mean(scores)) if len(scores) else 0.0
        out["auroc"] = None
        out["top10_precision"] = None
    return out


def audit_checkpoint(
    path: Path,
    *,
    worlds: int,
    max_steps: int | None,
    failure_window: int,
    seed_base: int,
) -> dict:
    system = _load_system(path)
    value = system.value
    value.read_only = True
    planner = getattr(system.policy, "planner", None)
    if planner is not None:
        planner.exploring = False
        planner.decision_noise = 0.0
        planner.curiosity_weight = 0.0
    behavior = getattr(system, "behavior", None)
    if behavior is not None:
        behavior.epsilon = 0.0

    gamma = float(getattr(value, "value_gamma", getattr(system.config, "gamma", 0.98)))
    cap = int(getattr(system.config, "max_episode_steps", 2000))
    limit = cap if max_steps is None else min(int(max_steps), cap)
    max_history = int(getattr(system.config, "max_history", 4))
    rows: list[dict] = []
    episodes: list[dict] = []

    for world in range(int(worlds)):
        env = system.env_factory(int(seed_base) + world)
        obs = np.asarray(env.reset(), dtype=float)
        system.encoder.reset()
        system.memory.reset()
        system.memory.update(obs)
        begin = getattr(system, "_begin_stage_demand", None)
        if begin is not None:
            begin()
        history = np.zeros(0, dtype=float)
        ep_rows: list[dict] = []
        failure = False
        for step in range(limit):
            state = system.state(obs, history)
            pain_pred, value_pred = value.predict_batch(state.as_array()[None])
            action = int(system.policy.act(state, history=history))
            next_obs, signal, done = env.step(action)
            signal, done = _with_terminal_signal(signal, done)
            next_obs = np.asarray(next_obs, dtype=float)
            next_history = advance_action_history(history, action, max_history)
            system.memory.update(next_obs, signal)
            advance = getattr(system, "_advance_stage_demand", None)
            if advance is not None:
                advance(next_obs)
            next_state = system.state(next_obs, next_history)
            _, value_next = value.predict_batch(next_state.as_array()[None])
            td_target = float(signal.dopamine) + gamma * (
                0.0 if done else float(value_next[0])
            )
            td_error = abs(td_target - float(value_pred[0]))
            risk_error = abs(float(pain_pred[0]) - float(signal.pain))
            world_error = 0.0
            try:
                predicted = system.world.predict(state, action, history)
                pv = np.asarray(predicted.as_array(), dtype=float).reshape(-1)
                nv = np.asarray(next_state.as_array(), dtype=float).reshape(-1)
                if pv.shape == nv.shape and pv.size:
                    world_error = float(np.mean((pv - nv) ** 2))
            except Exception:
                world_error = 0.0
            ep_rows.append({
                "episode": int(world),
                "step": int(step),
                "action": int(action),
                "value": float(value_pred[0]),
                "risk_pred": float(pain_pred[0]),
                "pain": float(signal.pain),
                "dopamine": float(signal.dopamine),
                "done": bool(done),
                "td_error": float(td_error),
                "risk_error": float(risk_error),
                "world_error": float(world_error),
            })
            obs = next_obs
            history = next_history
            if float(signal.pain) > 0.5:
                failure = True
                break
            if done:
                break
        # Mark the last `failure_window` transitions of a failed episode as
        # pre-failure.  This is the read-only label we want to predict.
        if failure:
            start = max(0, len(ep_rows) - int(failure_window))
            for index, row in enumerate(ep_rows):
                row["pre_failure"] = bool(index >= start)
        else:
            for row in ep_rows:
                row["pre_failure"] = False
        rows.extend(ep_rows)
        episodes.append({
            "episode": int(world),
            "steps": int(len(ep_rows)),
            "failure": bool(failure),
        })

    keys = ("td_error", "risk_error", "world_error")
    summary = {key: _summarize(rows, key) for key in keys}
    return {
        "checkpoint": str(path),
        "task": path.parent.name,
        "round": int(path.stem[1:]),
        "worlds": int(worlds),
        "transitions": len(rows),
        "episodes": episodes,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--failure-window", type=int, default=32)
    parser.add_argument("--seed-base", type=int, default=2_000_000)
    parser.add_argument("--out", default="")
    parser.add_argument("--dump", default="")
    args = parser.parse_args()

    reports = []
    dumps = []
    for item in args.checkpoints:
        path = Path(item)
        report = audit_checkpoint(
            path,
            worlds=args.worlds,
            max_steps=None if args.max_steps <= 0 else args.max_steps,
            failure_window=args.failure_window,
            seed_base=args.seed_base,
        )
        reports.append(report)
        print(
            "%s r%03d: %d transitions, %d failures, "
            "td_auroc=%s risk_auroc=%s world_auroc=%s"
            % (
                report["task"],
                report["round"],
                report["transitions"],
                sum(1 for ep in report["episodes"] if ep["failure"]),
                report["summary"]["td_error"]["auroc"],
                report["summary"]["risk_error"]["auroc"],
                report["summary"]["world_error"]["auroc"],
            ),
            flush=True,
        )
        if args.dump:
            dumps.append(report)
    payload = reports[0] if len(reports) == 1 else reports
    if args.out:
        Path(args.out).write_text(
            json.dumps(payload, indent=2), encoding="utf-8",
        )
    if args.dump:
        Path(args.dump).write_text(
            json.dumps(dumps, indent=2), encoding="utf-8",
        )


if __name__ == "__main__":
    main()
