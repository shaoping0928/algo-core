"""Small-sample check of the local prediction-error loop.

LineWalk is deterministic and one-hot: a correct edge set should drive the
next-state error toward the gate threshold.  PointMass is only partially
observable, so its edge model cannot be exact; the check there is that the
error stays finite and bounded rather than diverging.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    EdgeBank,
    LineWalk,
    LocalTransitionLearner,
    Node,
    NodeBank,
    PointMass,
    State,
)


def _line_bank(length: int = 5) -> NodeBank:
    return NodeBank([
        Node(
            id=index, name="pos%d" % index, kind="observed",
            start=index, stop=index + 1, observed=True,
        )
        for index in range(length)
    ])


def _point_bank() -> NodeBank:
    return NodeBank([
        Node(
            id=0, name="position", kind="observed",
            start=0, stop=1, observed=True,
        ),
    ])


def _windows(errors, width: int = 20):
    first = errors[:width]
    last = errors[-width:]
    return {
        "count": len(errors),
        "first_mean": float(np.mean(first)) if first else 0.0,
        "last_mean": float(np.mean(last)) if last else 0.0,
        "max": float(np.max(errors)) if errors else 0.0,
        "finite": bool(np.all(np.isfinite(errors))),
    }


def run_linewalk(episodes: int = 40, threshold: float = 0.05) -> dict:
    bank = _line_bank()
    edges = EdgeBank(record_association=False, record_transition=False)
    learner = LocalTransitionLearner(
        bank, edges, error_threshold=threshold, correction_rate=0.5,
    )
    errors = []
    for episode in range(int(episodes)):
        env = LineWalk(length=5, seed=episode)
        obs = env.reset()
        for _ in range(4):
            state = bank.annotate(State(np.asarray(obs, dtype=float)))
            prediction = learner.predict(state, 1, real=True)
            next_obs, _signal, done = env.step(1)
            actual = bank.annotate(State(np.asarray(next_obs, dtype=float)))
            result = learner.observe(prediction, actual)
            errors.append(float(result["error"]))
            obs = next_obs
            if done:
                break
    return {
        "threshold": float(threshold),
        "errors": _windows(errors),
        "edges": int(edges.summary()["edges"]),
        "trace": int(len(learner.trace)),
    }


def run_pointmass(episodes: int = 20, threshold: float = 0.02) -> dict:
    bank = _point_bank()
    edges = EdgeBank(record_association=False, record_transition=False)
    learner = LocalTransitionLearner(
        bank, edges, error_threshold=threshold, correction_rate=0.5,
    )
    errors = []
    for episode in range(int(episodes)):
        env = PointMass(seed=episode, cap=12)
        obs = env.reset()
        for step in range(12):
            state = bank.annotate(State(np.asarray(obs, dtype=float)))
            action = 2 if step % 3 else 0
            prediction = learner.predict(state, action, real=True)
            next_obs, _signal, done = env.step(action)
            actual = bank.annotate(State(np.asarray(next_obs, dtype=float)))
            result = learner.observe(prediction, actual)
            errors.append(float(result["error"]))
            obs = next_obs
            if done:
                break
    return {
        "threshold": float(threshold),
        "errors": _windows(errors),
        "edges": int(edges.summary()["edges"]),
        "trace": int(len(learner.trace)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linewalk-episodes", type=int, default=40)
    parser.add_argument("--pointmass-episodes", type=int, default=20)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_local_error.json",
    )
    args = parser.parse_args()
    report = {
        "linewalk": run_linewalk(args.linewalk_episodes),
        "pointmass": run_pointmass(args.pointmass_episodes),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for task, values in report.items():
        errors = values["errors"]
        print(
            "%s first=%.4f last=%.4f max=%.4f finite=%s edges=%d trace=%d"
            % (
                task, errors["first_mean"], errors["last_mean"],
                errors["max"], errors["finite"],
                values["edges"], values["trace"],
            )
        )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
