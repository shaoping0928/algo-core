"""Can a V4 rule survive, get called by another task, and actually help?

One observed scalar per step. No task can read another task's label. Each
paired training intervention starts from an exact copy of the same snapshot.
The cut and permutation interventions are strictly read-only evaluations.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent  # noqa: E402

PORTS = ("A", "B", "C", "shared", "unrelated")
N_TEST = 128
N_TRAIN = 170


def samples(seed, port, split, *, inputs_from=None):
    columns = np.random.default_rng(seed + 11000).permutation(6)
    rng = np.random.default_rng([seed, PORTS.index(inputs_from or port), split])
    n = N_TRAIN if split == 0 else N_TEST
    x = rng.uniform(-1.5, 1.5, (n, 6))
    if split == 2:
        x = np.sign(x) * rng.uniform(1.5, 2.0, x.shape)
    a, b, c, d, e, f = x[:, columns].T
    first = (a*b)**2 + d
    second = first*c + e
    labels = {"A": first, "B": second, "C": np.abs(second) + f,
              "shared": np.abs(a*b) + f, "unrelated": np.abs(c*e) + f}
    return x, labels[port]


def read(agent, port, data, *, cut=(), replace=()):
    """Disable a closed dependency set, or substitute earlier computed values.

    The original agent never issues a receipt. Only the disposable kernel copy
    gets a pending receipt or charges. No label enters freeze().
    """
    x, y = data
    graph = copy.copy(agent.graph)
    graph.nodes = {k: copy.copy(n) for k, n in graph.nodes.items()}
    if cut:
        for nid, node in graph.nodes.items():
            if graph.depends_on_any(nid, cut):
                node.status = "archived"
    graph.invalidate_topo()
    if replace:
        original = graph.evaluate_node_forward

        def substitute(node, *args, **kwargs):
            val, run = original(node, *args, **kwargs)
            if node.node_id in replace:
                val = replace[node.node_id][i-1]  # one common cyclic shift
            return val, run

        graph.evaluate_node_forward = substitute
    rows = []
    for i, obs in enumerate(x):
        k = copy.copy(agent.kernel)
        k.graph = graph
        rows.append(k.freeze(agent._obs_to_map(obs)))
    preds = np.array([r.formal_preds[port] for r in rows])
    return float(np.mean(np.abs(preds-y))), rows


def evaluate(agent, port, data, upstream):
    loss, rows = read(agent, port, data)
    usage, interventions = Counter(), {}
    for r in rows:
        hit = r.chosen_memory_hits[port]
        usage[r.chosen_nodes[port] or "baseline"] += 1
        if hit:
            usage["memory_" + hit.payload_kind] += 1
    for name, ids in upstream.items():
        called = 0
        for row in rows:
            nid = row.chosen_nodes[port]
            hit = row.chosen_memory_hits[port]
            if nid and not (hit and hit.payload_kind == "actual") and agent.graph.depends_on_any(nid, ids):
                called += 1
        available = {key: [row.node_values[key] for row in rows]
                     for key in ids if all(key in row.node_values for row in rows)}
        shuffled, shifted = read(agent, port, data, replace=available)
        removed, _ = read(agent, port, data, cut=ids)
        interventions[name] = {
            "ids": ids, "permuted_ids": list(available), "called": called,
            "permuted_mae": shuffled, "cut_mae": removed,
            "changed": sum(abs(a.formal_preds[port]-b.formal_preds[port]) > 1e-8
                           for a, b in zip(rows, shifted)),
        }
    return {"mae": loss, "usage": dict(usage), "interventions": interventions}


def train(agent, seed, port, *, forbid=(), inputs_from=None):
    agent.editor.forbidden_inputs_by_port[port] = tuple(forbid)
    start = agent.kernel.total_cost_spent
    path, promoted = {}, []
    validation = samples(seed, port, 3)
    for step, (x, y) in enumerate(zip(*samples(seed, port, 0, inputs_from=inputs_from)), 1):
        result = agent.settle(agent.predict(x), {port: float(y)})
        for nid in result["promoted"]:
            node = agent.graph.nodes.get(nid)
            if node is not None:
                promoted.append([step, nid, node.display()])
        if step in (48, 96):
            path[str(step)] = read(agent, port, tuple(v[:32] for v in validation))[0]
    if forbid:
        assert not any(agent.graph.depends_on_any(k, forbid) for k in agent.graph.active_nodes(port))
        for policy in agent.graph.memory.active_policies(port).values():
            assert not any(agent.graph.depends_on_any(k, forbid) for k in policy.key_names)
    return {"cost": agent.kernel.total_cost_spent - start, "development_mae": path, "promoted": promoted}


def snapshot(agent):
    return {k: {"expr": n.display(), "port": n.target_port, "deps": n.deps, "status": n.status,
                "royalty": n.royalty_gain} for k, n in agent.graph.active_nodes().items()}


def test(agent, seed, port, upstream):
    before = pickle.dumps(agent)
    results = evaluate(agent, port, samples(seed, port, 1), upstream)
    results["outside_mae"] = read(agent, port, samples(seed, port, 2))[0]
    results["nodes"] = snapshot(agent)
    assert before == pickle.dumps(agent)
    return results


def new_agent(seed):
    return UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], PORTS, seed=seed,
                                   activity_config=ActivityConfig())


class TrialTrace:
    """Observe returned trials and post-trim sites, without affecting search."""

    def __init__(self, agent, seed):
        self.field = agent.activity
        self.original = self.field.expand
        self.columns = np.random.default_rng(seed + 11000).permutation(6)
        self.records = {n: {"seen": 0, "kept": 0} for n in ("ab", "square", "A", "Ac", "B", "absB", "C")}
        self.calls = 0

    def observe(self, port, seeds, mat, *args, **kwargs):
        added, ref = self.original(port, seeds, mat, *args, **kwargs)
        self.calls += 1
        # The reference calculations below never enter the agent. Match the
        # numeric output on every fit row, including alternative expressions.
        a, b, c, d, e, f = (mat[f"x{i}"] for i in self.columns)
        p = a * b
        u = p**2 + d
        v = u*c + e
        trials = [*seeds.items(), *added]
        values = np.stack([arr for _, arr in trials])
        for name, expected in zip(self.records, (p, p**2, u, u*c, v, np.abs(v), np.abs(v)+f)):
            mask = np.max(np.abs(values - expected), axis=1) < 1e-8
            if not mask.any():
                continue
            hits = [trials[j][0] for j in np.flatnonzero(mask)]
            record = self.records[name]
            record["seen"] += 1
            record.setdefault("example", hits[0].format())
            record["kept"] += int(any(x.canonical_key() in self.field.sites[port] for x in hits))
        return added, ref

    def report(self):
        return {"calls": self.calls, "matches": self.records}


def direct(seed, target, streams):
    """Same raw observations in the same order, only the final objective from step one."""
    agent = new_agent(seed)
    trace = TrialTrace(agent, seed)
    stats = {"cost": 0., "promoted": [], "development_mae": {}}
    for i, source in enumerate(streams):
        with patch.object(agent.activity, "expand", trace.observe):
            result = train(agent, seed, target, inputs_from=source)
        stats["cost"] += result["cost"]
        stats["promoted"].extend([[step+i*N_TRAIN, key, expr] for step, key, expr in result["promoted"]])
        for step, loss in result["development_mae"].items():
            stats["development_mae"][str(int(step)+i*N_TRAIN)] = loss
        stats["development_mae"][str((i+1)*N_TRAIN)] = read(agent, target, samples(seed, target, 3))[0]
    return stats | test(agent, seed, target, {}) | {"trace": trace.report()}


def run(seed):
    agent = new_agent(seed)
    out = {"seed": seed, "columns": np.random.default_rng(seed+11000).permutation(6).tolist()}
    trace = TrialTrace(agent, seed)
    with patch.object(agent.activity, "expand", trace.observe):
        initial = train(agent, seed, "A")
    out["A"] = initial | test(agent, seed, "A", {}) | {"trace": trace.report()}
    a = tuple(agent.graph.active_nodes("A"))
    after_a = pickle.dumps(agent)

    # Sibling tasks share either part of A's internal computation, or no such part.
    for port in ("shared", "unrelated", "B"):
        for blocked in (True, False):
            agent = pickle.loads(after_a)
            stats = train(agent, seed, port, forbid=a if blocked else ())
            stats.update(test(agent, seed, port, {} if blocked else {"A": a}))
            out[port + ("_blocked" if blocked else "")] = stats

    # Continue from the normal B branch. Stop supplying B as well as A.
    b = tuple(agent.graph.active_nodes("B"))
    after_b = pickle.dumps(agent)
    for name, forbidden in (("C_blocked", a+b), ("C_without_B", b), ("C", ())):
        agent = pickle.loads(after_b)
        stats = train(agent, seed, "C", forbid=forbidden)
        stats.update(test(agent, seed, "C", {"A": a, "B": b} if name == "C" else {}))
        out[name] = stats
    out["retained"] = {p: read(agent, p, samples(seed, p, 1))[0] for p in ("A", "B")}
    out["B_direct"] = direct(seed, "B", ("A", "B"))
    out["C_direct"] = direct(seed, "C", ("A", "B", "C"))
    return out


def summarize(rows):
    results = {}
    for name in ("A", "B", "B_blocked", "B_direct", "C", "C_without_B", "C_blocked", "C_direct", "shared",
                 "shared_blocked", "unrelated", "unrelated_blocked"):
        group = [r[name] for r in rows]
        record = {
            "solved_at_48_96": [sum(r["development_mae"][s] < .05 for r in group) for s in ("48", "96")],
            "solved": sum(r["mae"] < .05 for r in group),
            "outside_solved": sum(r["outside_mae"] < .05 for r in group),
            "mae": mean(r["mae"] for r in group), "mean_cost": mean(r["cost"] for r in group),
        }
        if "trace" in group[0]:
            record["searches"] = sum(r["trace"]["calls"] for r in group)
            record["trace"] = {
                key: {kind: sum(r["trace"]["matches"][key][kind] > 0 for r in group)
                      for kind in ("seen", "kept")}
                for key in group[0]["trace"]["matches"]
            }
        for port in group[0]["interventions"]:
            arms = [r["interventions"][port] for r in group]
            record[port] = {
                "called": sum(a["called"] for a in arms), "changed": sum(a["changed"] for a in arms),
                "cut_mae": mean(a["cut_mae"] for a in arms),
                "permuted_mae": mean(a["permuted_mae"] for a in arms),
                "solved_and_permutation_breaks": sum(r["mae"] < .05 <= a["permuted_mae"]
                                                     for r, a in zip(group, arms)),
            }
        results[name] = record
    results["retained"] = {p: sum(r[p]["mae"] < .05 and r["retained"][p] < .05 for r in rows)
                           for p in ("A", "B")}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(171, 183)))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/capability/transfer.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, args.seeds))
    summary = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"train": N_TRAIN, "test": N_TEST, "summary": summary, "rows": rows},
                                      indent=2, allow_nan=False), encoding="utf-8")
    for name, record in summary.items():
        print(name, record)
