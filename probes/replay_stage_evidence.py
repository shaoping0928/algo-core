"""Check old passage boundaries under the last fit of architecture_learning_trace.

Offline only. Replaying the cut detector does not transfer any action credit.
"""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from core.arch import StageBridge, SystemConfig
from core.arch.types import Signal, Transition


def replay(trace, memory, bridge=None):
    rows = [Transition(
        np.asarray(f["before"]), f["action"], np.asarray(f["after"]),
        Signal(dopamine=f["reward"], pain=f["pain"], done=f["done"]),
        episode=f["episode"], step=f["step"],
    ) for f in memory["frames"]]
    if bridge is None:
        from probes.check_exit_conditions import advance_fit
        config = trace["rounds"][0]
        bridge = StageBridge(min_cut_gap=SystemConfig().stage_min_cut_gap, reward_mode="first",
                             partition_memory="partition_memory" in config,
                             rule_memory="rule_memory" in config)
        advance_fit(bridge, memory, 0, trace.get("held_stage_fit", len(trace["rounds"])) * 500,
                    rewards=True)
    schema = bridge.cut_schema()
    if schema != trace["rounds"][-1]["schema"]:
        raise ValueError("could not reproduce final cut definitions")
    events = {e["index"]: e for e in trace["settlements"]}
    closed = {}
    with bridge.evaluation():
        for index, row in enumerate(rows):
            if row.step == 0:
                bridge.begin_episode()
                start = index
            source = bridge._current_stage
            hits = bridge.observe_step(row.obs, row.next_obs, row.signal, row.signal.done,
                                       action=row.action)
            if hits or row.signal.done:
                closed[index] = (start, source, hits[0] if hits else "terminal", list(hits))
                start = index + 1
    records = []
    for p in memory["passages"]:
        s = p["settlement"]
        if not s or not s["applied"] or s["schema"] == schema:
            continue
        index = p["stop"] - 1
        current = closed.get(index, ())
        same = current[:3] == (p["first"], p["source"], p["target"])
        hits = events[index]["hits"]
        status = ("changed_passage" if not same else
                  "changed_hits" if current[3] != hits else "same_boundary")
        records.append(dict(index=index, status=status, old_hits=hits,
                            new_hits=current[3] if current else None))
    return dict(counts=dict(Counter(r["status"] for r in records)), records=records)


if __name__ == "__main__":
    root = Path(os.environ.get("LEARNING_TRACE_DIR", "results/learning_trace_scoped"))
    for file in sorted(root.glob("*/trace.json")):
        result = replay(json.loads(file.read_text(encoding="utf8")),
                        json.loads(file.with_name("memory.json").read_text(encoding="utf8")))
        file.with_name("cut_replay.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(file.parent.name, result["counts"])
