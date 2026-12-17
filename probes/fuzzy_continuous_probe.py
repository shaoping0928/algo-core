"""Probe: fuzzy regional pointers over continuous observation vectors.

Stored transitions lie on a grid of directions on the unit circle.  A query
state lies between grid points; exact tuple lookup misses it and falls back to
zero.  The fuzzy controller activates nearby angular regions, compares stored
state descriptors, and reads the stored successor vector.  Scoring updates use
only the next-observation MSE, not any task reward.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (
    ContextProfile,
    FuzzyPointerConfig,
    FuzzyReferenceController,
)


def direction(angle):
    return (math.cos(angle), math.sin(angle))


def mse(prediction, actual):
    p = prediction if isinstance(prediction, (tuple, list)) else (prediction,)
    a = actual if isinstance(actual, (tuple, list)) else (actual,)
    return sum((float(x) - float(y)) ** 2 for x, y in zip(p, a)) / len(a)


def build_scene(angles, rotation, *, use_experience=True):
    controller = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=use_experience),
        loss=mse,
    )
    groups = [[] for _ in range(4)]
    memory = {}
    for index in range(angles):
        angle = 2.0 * math.pi * index / angles
        state = direction(angle)
        successor = direction(angle + rotation)
        profile = ContextProfile(context={"state": state})
        node = controller.remember(successor, profile)
        groups[int(angle / (math.pi / 2.0)) % 4].append(node)
        memory[state] = successor
    summaries = [controller.group(group) for group in groups if group]
    root = controller.group(summaries)
    controller.focus(root)
    return controller, memory


def run(angles=32, train=64, tests=128, rotation=0.12):
    shuffled = []
    for index in range(angles):
        angle = 2.0 * math.pi * index / angles
        successor = direction(angle + rotation)
        shuffled.append((direction(angle), successor))
    memory = dict(shuffled)

    controller, _ = build_scene(angles, rotation, use_experience=True)
    golden = 0.6180339887498949
    train_loss = 0.0
    for index in range(train):
        angle = 2.0 * math.pi * (((index + 1) * golden) % 1.0)
        observation = direction(angle)
        actual = direction(angle + rotation)
        profile = ContextProfile(context={"state": observation})
        result = controller.forecast(
            ("q", index), profile, baseline=(0.0, 0.0), learn=True,
        )
        train_loss += mse(result.value, actual)
        controller.settle(actual, context=("q", index),
                          prediction=result.value)

    fuzzy_loss = exact_loss = baseline_loss = 0.0
    fuzzy_hits = exact_hits = 0
    for index in range(tests):
        angle = 2.0 * math.pi * (((index + 0.37) * golden) % 1.0)
        observation = direction(angle)
        actual = direction(angle + rotation)
        baseline = (0.0, 0.0)
        baseline_loss += mse(baseline, actual)
        exact = memory.get(observation, baseline)
        exact_loss += mse(exact, actual)
        exact_hits += int(solution_matches(exact, actual))
        profile = ContextProfile(context={"state": observation})
        result = controller.forecast(
            ("t", index), profile, baseline=baseline,
        )
        fuzzy_loss += mse(result.value, actual)
        fuzzy_hits += int(result.reason == "selected")
    return {
        "angles": angles,
        "train": train,
        "tests": tests,
        "train_mse": train_loss / train if train else 0.0,
        "frozen": {
            "baseline_mse": baseline_loss / tests if tests else 0.0,
            "exact_mse": exact_loss / tests if tests else 0.0,
            "fuzzy_mse": fuzzy_loss / tests if tests else 0.0,
            "exact_selected": exact_hits,
            "fuzzy_selected": fuzzy_hits,
        },
        "experience": {
            "entries": len(controller.experience.entries),
            "nodes": len(controller.experience.nodes),
            "step": controller.experience.step,
        },
    }


def solution_matches(prediction, actual, tolerance=1e-9):
    return mse(prediction, actual) <= tolerance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--angles", type=int, default=32)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--tests", type=int, default=128)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.angles, args.train, args.tests)
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
