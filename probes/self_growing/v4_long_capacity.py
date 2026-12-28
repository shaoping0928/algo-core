"""Replay one long trajectory and inspect actual capacity decisions before eviction."""
import argparse
from collections import Counter
from copy import copy
import json
from statistics import mean
from unittest.mock import patch

from probes.self_growing.v4_long_evolution import OUT, UNIT, _write, short


def _losses(graph, config, snapshot, inputs):
    """Score fixed scalar expressions independently. Never commit their state."""
    if any(n.stateful for n in snapshot):
        return None
    losses = {n.node_id: [] for n in snapshot}
    for x, y in inputs:
        vals = dict(zip(graph.input_names, map(float, x)))
        for node in snapshot:
            if not all(d in vals for d in node.deps):
                continue
            pred, _ = graph.evaluate_node_forward(node, vals, trace=False)
            if pred is not None:
                vals[node.node_id] = pred
                losses[node.node_id].append(abs(config.bounded("y", pred) - y))
    return {nid: mean(v) for nid, v in losses.items() if len(v) == len(inputs)}


def trace(path):
    ref = json.loads(path.read_bytes())
    seed, arm, mode = ref["seed"], ref["arm"], ref["mode"]
    events = {row["t"]: row for row in ref["events"] if row["t"] > UNIT
              and any(n.startswith("n") for n in row["events"].get("promoted", []))}
    rows = []
    snapshots = {}
    original = short._point

    def observe(agent, test, step, rolling, seen):
        if step == 0:
            kernel = agent.kernel
            enforce = kernel._enforce_homeostasis
            observed = set()
            def enforce_with_trace():
                t = kernel.step_clock
                if t not in events:
                    return enforce()
                if t in observed:
                    # A wake-up can trigger a second sweep on the same step.
                    removed = enforce()
                    for r in rows:
                        if r["t"] == t:
                            r["removed"].extend(removed)
                    return removed
                observed.add(t)
                active = agent.graph.active_nodes("y")
                snapshots[t] = (agent.graph, kernel.config, [copy(active[n])
                    for n in agent.graph.active_topological_order() if n in active])
                refs = kernel._active_upstream_refs()
                details = {n:dict(expr=node.display(), parents=[d for d in node.deps if d in active],
                                  blocked=n in refs, total=node.total_value, status=node.status,
                                  marginal=kernel._counterfactual_marginal_delta(n))
                           for n, node in active.items()}
                removed = enforce()
                event = events[t]
                for n in event["events"]["promoted"]:
                    if not n.startswith("n"):
                        continue
                    if n not in details:
                        raise RuntimeError(f"Missing promoted node {n} at {t}")
                    rows.append(dict(t=t, promoted=n, validation=event["gain"].get(n),
                                     removed=list(removed), before=details, cap=kernel.config.max_active_per_port,
                                     only_unprotected=set(active) - refs == {n},
                                     same_step=n in event["events"].get("demoted", [])))
                return removed
            kernel._enforce_homeostasis = enforce_with_trace
        point = original(agent, test, step, rolling, seen)
        old = ref["points"][str(step)]
        if any(point[key] != old[key] for key in ("predictions", "cost", "chosen")):
            raise RuntimeError("Probe changed the learning trajectory")
        return point

    tasks = short.bench.tasks
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    with patch.object(short, "_STEPS", tuple(map(int, ref["points"]))), patch.object(short, "_point", observe):
        result = short._run(seed, arm, mode, snapshot)
        train, test = short._inputs(seed)
    if ref["events"] != result["events"] or len(rows) != sum(
            n.startswith("n") for row in events.values() for n in row["events"]["promoted"]):
        raise RuntimeError("Replayed event log differs")
    totals = Counter(promotions=len(rows), immediate=sum(r["same_step"] for r in rows),
                     removed_by_capacity=sum(r["promoted"] in r["removed"] for r in rows),
                     only_unprotected=sum(r["only_unprotected"] and r["same_step"] for r in rows))
    for row in rows:
        i, nid = row["t"], row["promoted"]
        if not row["same_step"]:
            continue
        for name, inputs in (("future64", train[i:i+64]), ("holdout", test)):
            if name == "future64" and len(inputs) < 64:
                continue
            losses = _losses(*snapshots[i], inputs)
            if not losses or nid not in losses:
                continue
            kept = {n:e for n,e in losses.items() if n not in row["removed"]}
            if kept:
                row[name] = dict(mae=losses[nid], alternatives=kept, gap=losses[nid]-min(kept.values()))
                totals[name+"_checked"] += 1
                totals[name+"_better"] += int(row[name]["gap"] < 0)
    print(path.stem, totals)
    _write(path.with_suffix(".capacity.json"), dict(summary=totals, records=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams", nargs="*", default=["33_cold_base"])
    args = parser.parse_args()
    for stem in args.streams:
        trace(OUT / (stem + ".json"))
