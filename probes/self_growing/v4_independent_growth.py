"""Matched one-port V4 growth trials. Only the final scalar supplies feedback."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import _eval_expr_batch
from core.self_growing.v4.graph import UnifiedGraph
from probes.self_growing.v4_capability_transfer import N_TEST, N_TRAIN, TrialTrace, read, samples, snapshot

SUITES = {"dev": range(171, 183), "check": range(311, 323)}
TASKS = {"B": "((a*b)**2+d)*c+e", "branch": "abs(a-b)*(c+d)+e", "product": "a*b", "noise": "N(0,1)"}
ARMS = ("base", "growth")


def dataset(seed, task, split, columns):
    # Match the two input streams and the B-only supervision of the transfer probe.
    if split == 0:
        batches = [samples(seed, "B", 0, inputs_from=k) for k in ("A", "B")]
        x, y = (np.concatenate(pair) for pair in zip(*batches))
    else:
        x, y = samples(seed, "B", split)
    a, b, c, d, e, _ = x[:, columns].T
    if task == "branch":
        y = np.abs(a - b) * (c + d) + e
    elif task == "product":
        y = a * b
    elif task == "noise":
        y = np.random.default_rng([seed, 9, split]).normal(size=len(x))
    return x, y


def source(row):
    hit = row.chosen_memory_hits["y"]
    rule = row.chosen_nodes["y"] or "baseline"
    if hit is None:
        return rule
    return hit.policy_id if hit.payload_kind == "actual" else f"{rule}+{hit.policy_id}"


def selected_parts(agent, rows, columns, held):
    """Identify A on both frozen splits, then rotate its values only within the IID split."""
    mat = {k: np.asarray([r.node_values[k] for r in rows])
           for k in rows[0].node_values if all(k in r.node_values for r in rows)}
    a, b, c, d, e, _ = (mat[f"x{i}"] for i in columns)
    hidden = (a * b)**2 + d
    checks = {"ab": a * b, "square": (a * b)**2, "A": hidden, "Ac": hidden * c, "B": hidden * c + e}
    found = {}
    chosen = sorted({source(row).split("+")[0] for row in rows})
    nodes = agent.graph.active_nodes()
    programs, donors = {}, {}
    # Recompile a disposable copy with a private scalar in place of each matched
    # A. Unaffected parts, learned affine coefficients and routing costs stay fixed.
    def substitute(expr):
        value = _eval_expr_batch(expr, mat)
        if value is not None:
            for name, expected in checks.items():
                if np.max(np.abs(expected - value)) < 1e-8:
                    found.setdefault(name, expr.format())
        args = tuple(substitute(child) for child in expr.args)
        if value is not None and np.max(np.abs(hidden - value)) < 1e-8:
            key = f"_donor{len(donors)}"
            donors[key] = value[:len(held[0])]
            return ExprNode("var", key)
        return replace(expr, args=args)

    for nid in chosen:
        node = nodes.get(nid)
        if not node or node.expr_tree is None or node.stateful:
            continue
        altered = substitute(node.expr_tree)
        if altered != node.expr_tree:
            programs[nid] = RuleProgram.compile(altered, scale=node.scale, bias=node.bias)
    if not programs:
        return found, None

    original = UnifiedGraph.evaluate_node_forward
    indices = {tuple(x): i for i, x in enumerate(held[0])}
    assert len(indices) == len(held[0])

    def rotated(graph, node, inputs, **kwargs):
        value, run = original(graph, node, inputs, **kwargs)
        if node.node_id in programs:
            prog = programs[node.node_id]
            i = indices[tuple(inputs[k] for k in graph.input_names)]
            def infer(j):
                result = prog.run({**inputs, **{k: float(v[j]) for k, v in donors.items()}}, trace=False)
                assert result.status == "end"
                return result.image.cells[prog.output]
            assert abs(infer(i) - value) < 1e-7
            value = infer(i - 1)
        return value, run

    with patch.object(UnifiedGraph, "evaluate_node_forward", rotated):
        loss, shifted = read(agent, "y", held)
    intact = rows[:len(shifted)]
    return found, dict(nodes=list(programs), mae=loss,
                       changed=sum(abs(a.formal_preds["y"] - b.formal_preds["y"]) > 1e-8
                                   for a, b in zip(intact, shifted)),
                       rerouted=sum(source(a) != source(b) for a, b in zip(intact, shifted)))


def config(arm):
    return ActivityConfig() if arm == "base" else ActivityConfig(independent_growth=True)


def run(job):
    seed, task, arm = job
    columns = np.random.default_rng(seed + 11_000).permutation(6).tolist()
    agent = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed, activity_config=config(arm))
    trace = TrialTrace(agent, seed) if task == "B" else None
    promotions = []
    with patch.object(agent.activity, "expand", trace.observe) if trace else nullcontext():
        for step, (x, y) in enumerate(zip(*dataset(seed, task, 0, columns)), 1):
            report = agent.settle(agent.predict(x), {"y": float(y)})
            for nid in report["promoted"]:
                node = agent.graph.nodes.get(nid)
                expr = node.display() if node else agent.graph.memory.policies[nid].format()
                promotions.append({"step": step, "node": nid, "expr": expr})

    before = pickle.dumps(agent)
    held = dataset(seed, task, 1, columns)
    loss, rows = read(agent, "y", held)
    outside_loss, outside_rows = read(agent, "y", dataset(seed, task, 2, columns))
    result = dict(seed=seed, columns=columns, task=task, arm=arm, cost=agent.kernel.total_cost_spent,
                  mae=loss, outside_mae=outside_loss, nodes=snapshot(agent), promotions=promotions,
                  chosen=Counter(map(source, rows)), outside_chosen=Counter(map(source, outside_rows)),
                  policies={k: p.format() for k, p in agent.graph.memory.active_policies("y").items()},
                  activity={k: v for k, v in agent.activity.summary().items() if k != "sites"})
    if trace:
        result["trace"] = trace.report()
        result["selected_parts"], result["shift_A"] = selected_parts(agent, rows + outside_rows, columns, held)
    assert pickle.dumps(agent) == before, "frozen evaluation changed the agent"
    return result


def summarize(group):
    out = dict(n=len(group), mae=mean(r["mae"] for r in group),
               outside_mae=mean(r["outside_mae"] for r in group),
               mean_cost=mean(r["cost"] for r in group),
               trials=sum(r["activity"]["trials"] for r in group),
               promoted_seeds=sum(bool(r["promotions"]) for r in group),
               promotions=sum(len(r["promotions"]) for r in group))
    if group[0]["task"] != "noise":
        out["solved"] = sum(r["mae"] < .05 for r in group)
        out["outside_solved"] = sum(r["outside_mae"] < .05 for r in group)
        out["both"] = sum(max(r["mae"], r["outside_mae"]) < .05 for r in group)
    if group[0]["task"] == "B":
        out["searches"] = sum(r["trace"]["calls"] for r in group)
        out["trace"] = {}
        for key in ("ab", "square", "A", "Ac", "B"):
            out["trace"][key] = {
                stat: sum(r["trace"]["matches"][key][stat] > 0 for r in group) for stat in ("seen", "kept")
            }
            out["trace"][key]["selected"] = sum(key in r["selected_parts"] for r in group)
        affected = [r for r in group if r["shift_A"]]
        if affected:
            out["shift_A"] = dict(n=len(affected), intact_mae=mean(r["mae"] for r in affected),
                                  mae=mean(r["shift_A"]["mae"] for r in affected),
                                  changed=sum(r["shift_A"]["changed"] for r in affected),
                                  rerouted=sum(r["shift_A"]["rerouted"] for r in affected),
                                  breaks=sum(r["mae"] < .05 <= r["shift_A"]["mae"] for r in affected))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="dev")
    parser.add_argument("--seeds", nargs="+", type=int, help="override the chosen suite")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seeds = args.seeds or list(SUITES[args.suite])
    configs = {arm: asdict(config(arm)) for arm in args.arms}
    jobs = [(s, t, a) for t in args.tasks for s in seeds for a in args.arms]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    summary = {}
    for task in args.tasks:
        summary[task] = {}
        for arm in args.arms:
            stats = summarize([r for r in rows if r["task"] == task and r["arm"] == arm])
            summary[task][arm] = stats
            print(task, arm, stats)
    report = dict(seeds=seeds, train=2*N_TRAIN, test=N_TEST, configs=configs,
                  tasks={t: TASKS[t] for t in args.tasks}, summary=summary, rows=rows)
    output = args.output or ROOT / f"results/self_growing/capability/independent_{args.suite}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
