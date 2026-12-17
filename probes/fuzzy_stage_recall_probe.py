"""Probe: StageRecall fuzzy fallback over continuous observation states."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (
    FuzzyPointerConfig,
    Signal,
    StageRecallConfig,
    State,
    Transition,
)
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import ActiveStageDemand, StageBridge
from core.arch.stage_demand import StageLedger
from core.arch.stage_recall import StageRecall


def direction(angle):
    return (math.cos(angle), math.sin(angle))


def mse(prediction, actual):
    return float(np.mean(
        (np.asarray(prediction, dtype=float)
         - np.asarray(actual, dtype=float)) ** 2
    ))


def demand():
    return ActiveStageDemand(
        10, "target", 0, 0.5, True, 3.0, 0.9, StageLedger((), (), ()),
    )


def episode_tree(episode, angles, rotation, query_angle):
    tree = ExperienceTree()
    for index in range(angles):
        angle = 2.0 * math.pi * index / angles
        tree.append(Transition(
            np.asarray(direction(angle), dtype=float), 1,
            np.asarray(direction(angle + rotation), dtype=float),
            Signal(done=False), episode, index,
        ))
    tree.append(Transition(
        np.zeros(2), 0,
        np.asarray(direction(query_angle), dtype=float),
        Signal(done=False), episode, angles,
    ))
    return tree


def run(angles=16, tests=32, rotation=0.12):
    exact = StageRecall(StageRecallConfig(target="observation"), 2, StageBridge())
    fuzzy = StageRecall(
        StageRecallConfig(
            target="observation", fuzzy=FuzzyPointerConfig(),
        ),
        2, StageBridge(),
    )
    golden = 0.6180339887498949
    exact_loss = fuzzy_loss = 0.0
    exact_resolved = fuzzy_resolved = 0
    for index in range(tests):
        angle = 2.0 * math.pi * (((index + 0.37) * golden) % 1.0)
        query_state = np.asarray(direction(angle), dtype=float)
        actual = np.asarray(direction(angle + rotation), dtype=float)
        state = State(query_state)
        tree = episode_tree(index, angles, rotation, angle)
        q_exact = exact.prepare(tree, index, State(query_state), demand())
        q_fuzzy = fuzzy.prepare(tree, index, State(query_state), demand())
        baseline = np.zeros((1, 2), dtype=float)
        p_exact = q_exact.stage_states(baseline, [1])[0]
        p_fuzzy = q_fuzzy.stage_states(baseline, [1])[0]
        exact_loss += mse(p_exact, actual)
        fuzzy_loss += mse(p_fuzzy, actual)
        exact_resolved += int(bool(q_exact.trace))
        fuzzy_resolved += int(bool(q_fuzzy.trace))
    return {
        "angles": angles,
        "tests": tests,
        "exact_only": {
            "mse": exact_loss / tests if tests else 0.0,
            "resolved": exact_resolved,
        },
        "fuzzy_fallback": {
            "mse": fuzzy_loss / tests if tests else 0.0,
            "resolved": fuzzy_resolved,
        },
        "fuzzy_experience": {
            "entries": len(fuzzy.fuzzy_scorer.table.entries),
            "step": fuzzy.fuzzy_scorer.table.step,
        },
        "exact_rule_evidence": len(exact.rules.evidence),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--angles", type=int, default=16)
    parser.add_argument("--tests", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.angles, args.tests)
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
