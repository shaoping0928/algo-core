"""Outcome/termination smoke test on the analytic walk.

The world model predicts the next state (T1).  With ``outcomes=True`` it also
predicts the signal of the transition; ``TerminationModel`` predicts whether
``done``/``pain``/``goal`` occurs within k steps (Tk).  LineWalk is used because
the terminal outcomes are exact and the state is one-hot.

Usage:
    python probes/architecture_outcome_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    LineWalk,
    SystemConfig,
    TerminationModel,
    build_reference_system,
)


def actual_signal(pos: int, action: int):
    env = LineWalk(5, 0)
    env.pos = int(pos)
    _obs, signal, _done = env.step(int(action))
    return signal


def main() -> None:
    config = SystemConfig(
        rounds=3,
        steps_per_round=300,
        max_episode_steps=20,
        horizon=3,
        epsilon=0.5,
        epsilon_decay=0.5,
        seed=0,
    )
    system = build_reference_system(
        lambda seed: LineWalk(5, seed), config, outcomes=True,
    )
    transitions = []
    for _ in range(3):
        transitions.extend(system.collect_round())
    encoded = system.fit(transitions)
    print("rows=%d" % len(encoded))

    print("T1 outcome prediction (actual -> predicted):")
    match = 0
    total = 0
    for pos in range(1, 4):
        for action in (0, 1):
            state = system.state(np.eye(5)[pos], np.zeros(0))
            predicted = system.world.predict_signal(
                state, action, np.zeros(0),
            )
            actual = actual_signal(pos, action)
            total += 1
            if (
                int(predicted.done) == int(actual.done)
                and int(predicted.pain > 0.5) == int(actual.pain > 0.5)
                and (
                    (predicted.dopamine > 0.5)
                    == (actual.dopamine > 0.5)
                )
            ):
                match += 1
            print(
                "pos=%d a=%d actual(pain=%.0f done=%d dop=%.0f) "
                "pred(pain=%.2f done=%d dop=%.2f)"
                % (
                    pos, action, actual.pain, actual.done,
                    actual.dopamine, predicted.pain, predicted.done,
                    predicted.dopamine,
                )
            )
    print("terminal-class match %d/%d" % (match, total))

    termination = TerminationModel(
        5, (0, 1), horizons=(1, 2, 4), ridge=1e-3,
    )
    termination.fit(encoded)
    print("\nTk termination prediction:")
    for pos, action in ((1, 0), (3, 1), (3, 0)):
        state = system.state(np.eye(5)[pos], np.zeros(0))
        print(
            "pos=%d a=%d %s"
            % (pos, action, termination.predict(state, action))
        )


if __name__ == "__main__":
    main()
