"""Evaluate the opt-in unified self/state model on the real host stream.

Usage:
    python -B -m probes.unified_self_probe
    python -B -m probes.unified_self_probe --steps 180 --epochs 120
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from core.arch import UnifiedSelfConfig
from probes.internal_state_transition_probe import build_host, warm_source


def _mae(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size == 0:
        return 0.0
    return float(np.mean(np.abs(left - right)))


def _input_change_mask(rows, graph):
    changed = []
    for row in rows:
        before = graph.encode(row.state)[graph.state_dim:]
        after = graph.encode(row.next_state)[graph.state_dim:]
        changed.append(bool(np.any(np.abs(after - before) > 1e-12)))
    return np.asarray(changed, dtype=bool)


def run(steps: int = 600, epochs: int = 80, train_fraction: float = 0.6,
        seed: int = 0) -> dict:
    config = UnifiedSelfConfig(
        hidden_dims=(48, 24), epochs=int(epochs), batch_size=64, seed=int(seed),
    )
    source = warm_source()
    host = build_host(source, mode="live", unified_self=config)
    rows = host.collect_round(int(steps))
    # Fit the host's ordinary models on this stream, then train the unified
    # model deliberately on an earlier segment only.
    host.fit(rows)
    model = host.unified_self
    replay = list(model.replay)
    cut = max(1, min(len(replay) - 1, int(train_fraction * len(replay))))
    train_rows, test_rows = replay[:cut], replay[cut:]
    model.fit(train_rows)
    report = {
        "config": asdict(config),
        "host": {
            "steps": int(steps),
            "transitions_collected": len(rows),
            "unified_samples": len(replay),
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "node_graph_dim": int(model.graph.dim),
            "state_dim": int(model.graph.state_dim),
            "input_dim": int(model.graph.input_dim),
            "internal_actions": list(model.internal_actions),
            "shared_internal_inputs": int(sum(
                not node.internal_only
                for node in host.node_bank.input_nodes
                if node.name.startswith("internal.rule.")
            )),
        },
        "prediction": model.evaluate(test_rows),
    }
    graph = model.graph
    changed = _input_change_mask(test_rows, graph)
    if changed.any():
        pred, cur, actual = [], [], []
        for row in (test_rows[index] for index in np.flatnonzero(changed)):
            cur.append(graph.encode(row.state))
            actual.append(graph.encode(row.next_state))
            pred.append(model.predict_values(
                row.state, row.external_action, row.internal_action,
            ))
        start, stop = graph.state_dim, graph.dim
        report["changed_internal_rows"] = {
            "count": int(changed.sum()),
            "input_mae": _mae(np.stack(pred)[:, start:stop],
                              np.stack(actual)[:, start:stop]),
            "input_baseline_mae": _mae(np.stack(cur)[:, start:stop],
                                       np.stack(actual)[:, start:stop]),
        }
    # Counterfactual availability on the latest test state: all declared
    # internal operations are scored through the same unified predictor.
    state = test_rows[-1].state
    external = test_rows[-1].external_action
    predictions = model.predict_counterfactuals(state, external)
    baseline = predictions["none"]
    baseline_inputs = graph.encode(baseline)[graph.state_dim:]
    report["counterfactual"] = {
        "external_action": int(external),
        "actions": list(predictions),
        "input_l1_vs_none": {
            name: float(np.sum(np.abs(
                graph.encode(predicted)[graph.state_dim:] - baseline_inputs
            )))
            for name, predicted in predictions.items()
        },
    }
    report["test_action_counts"] = {
        name: int(sum(row.internal_action == name for row in test_rows))
        for name in model.internal_actions
    }
    return report


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    steps, epochs = 600, 80
    if "--steps" in args:
        steps = int(args[args.index("--steps") + 1])
    if "--epochs" in args:
        epochs = int(args[args.index("--epochs") + 1])
    report = run(steps=steps, epochs=epochs)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    output = Path("results/unified_self/host_probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
