"""Can independently learned next-node programs drive one another without labels?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.self_growing.reaction import ReactionField
from core.self_growing.v4 import UnifiedSelfGrowingAgent


NAMES = tuple(f"x{i}" for i in range(6))
PORTS = ("x0", "x1", "x2", "x4")


def transition(row, reverse):
    # Environment only. Never passed to the workspace.
    x, a, b, stride, k, factor = row
    return dict(x0=a if (k < 0) ^ reverse else b, x1=x + stride, x2=x - stride, x4=x * factor)


def train(seed, reverse):
    learner = UnifiedSelfGrowingAgent(NAMES, PORTS, seed=seed, memory_max_slots=0)
    # Independent one-step samples. No adjacency or recurrent rollout is demonstrated.
    learner.editor.isolate_target_ports = True
    learner.editor.non_temporal_ports.update(PORTS)
    for row in np.random.default_rng(seed).uniform(-2, 2, (128, len(NAMES))):
        learner.settle(learner.predict(row), transition(row, reverse))
    return learner


def export(learner):
    # Use the actual incumbent picked by V4, with no search for a better alternative.
    chosen = learner.preview([0.0] * len(NAMES)).chosen_nodes
    return {port: learner.graph.nodes[nid] for port, nid in chosen.items() if nid is not None}


def evaluate(seed, reverse):
    learner = train(seed, reverse)
    nodes = export(learner)
    rules = {port: node.program for port, node in nodes.items()}
    before = learner.summary()
    clock = learner.kernel.step_clock
    correct = 0
    example = []
    inputs = np.random.default_rng(seed + 10000).uniform(-1, 1, (32, 3)).tolist()
    for i, (value, stride, factor) in enumerate([[1.5, 1., 1.], *inputs]):
        field = ReactionField(rules)
        # Give three numbers just once. Thereafter, supply only computation time.
        initial = {"x0": value, "x3": stride, "x5": factor}
        events = field.run(initial, waves=1) + field.run(waves=15)
        trace = [dict(tick=e.tick, node=e.node, value=e.value) for e in events]
        if i == 0:
            example = trace
            continue
        # Score after the field stops. Never feed an imagined state into training.
        expected = []
        for _ in range(8):
            row = (value, value + stride, value - stride, stride, value * factor, factor)
            value = transition(row, reverse)["x0"]
            expected.append(value)
        actual = [e.value for e in events if e.node == "x0" and e.value is not None]
        correct += int(len(actual) == 8 and np.allclose(actual, expected, rtol=0., atol=1e-8))
    assert learner.summary() == before
    assert learner.kernel.step_clock == clock
    return dict(seed=seed, reverse=reverse, programs={k: v.display() for k, v in nodes.items()},
                correct=correct, total=len(inputs), example=example,
                learner_clock=learner.kernel.step_clock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
    parser.add_argument("--output", type=Path, default=Path("results/self_growing/reaction_seed.json"))
    args = parser.parse_args()
    rows = [evaluate(seed, rev) for seed in args.seeds for rev in (False, True)]
    for rev in (False, True):
        group = [row for row in rows if row["reverse"] == rev]
        print("reverse", rev, sum(row["correct"] for row in group), "/", sum(row["total"] for row in group))
        print(group[0]["programs"])
        print([e["value"] for e in group[0]["example"] if e["node"] == "x0"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
