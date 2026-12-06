"""Compare forward, backward, and bidirectional meetings on a short walk.

The index is read from real position transitions. Shuffled destinations keep
the same support and are the negative control. Nothing is executed.
"""

import json
from pathlib import Path

import numpy as np

from core.arch import EdgeBank, FeatureGraph, meet, node_feature
from core.arch.toy import LineWalk


def collect(episodes: int = 40) -> EdgeBank:
    bank = EdgeBank()
    env = LineWalk(length=5, seed=0)
    for episode in range(episodes):
        env.seed = episode
        obs = env.reset()
        for _ in range(6):
            pos = int(np.argmax(obs))
            action = 1
            obs, _signal, done = env.step(action)
            bank.observe_transition(pos, int(np.argmax(obs)), action=action)
            if done:
                break
    return bank


def summarize(graph: FeatureGraph, mode: str) -> dict:
    rows = [
        meet(graph, node_feature(start), node_feature(4), depth=4, mode=mode)
        for start in (1, 2, 3)
    ]
    return {
        "reached": int(sum(row.reached for row in rows)),
        "mean_confidence": float(np.mean([row.confidence for row in rows])),
        "unknown": int(sum(row.unknown_mass for row in rows)),
        "requests": int(sum(row.request is not None for row in rows)),
    }


def main():
    bank = collect()
    graph = FeatureGraph.from_edge_bank(bank, width=5)
    control = graph.reversed()
    report = {
        "edges": bank.summary()["edges"],
        "compositions": len(graph.compositions),
        "real": {mode: summarize(graph, mode) for mode in ("forward", "backward", "both")},
        "reversed": {mode: summarize(control, mode) for mode in ("forward", "backward", "both")},
    }
    path = Path("results") / "architecture_feature_meeting.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
