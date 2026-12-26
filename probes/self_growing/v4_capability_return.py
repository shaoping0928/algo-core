"""A -> B -> A without task IDs. Test exact-node recall against matched controls."""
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
from core.self_growing.v4 import edits  # noqa: E402


def _data(seed, columns, count, task):
    x = np.random.default_rng(seed).uniform(-1.5, 1.5, (count, 6))
    a, b, c, d, e, f = x[:, columns].T
    y = (a * b) ** 2 + d if task == "A" else np.abs(c - e) + f + 0.4
    return list(zip(x, y.tolist()))


def _source(receipt):
    hit = receipt.chosen_memory_hits["y"]
    rule = receipt.chosen_nodes["y"] or "base"
    if not hit:
        return rule
    return hit.policy_id if hit.payload_kind == "actual" else f"{rule}+{hit.policy_id}"


def _frozen(agent, samples):
    before = pickle.dumps(agent)
    graph = copy.copy(agent.graph)
    graph.nodes = {k: copy.copy(v) for k, v in graph.nodes.items()}
    graph.invalidate_topo()
    sources, errors = Counter(), []
    for x, y in samples:
        k = copy.copy(agent.kernel)
        k.graph = graph
        receipt = k.freeze(agent._obs_to_map(x))
        errors.append(abs(receipt.formal_preds["y"] - y))
        sources[_source(receipt)] += 1
    assert pickle.dumps(agent) == before
    return dict(mae=mean(errors), sources=dict(sources))


def _phase(agent, train, test, prior=()):
    start = agent.kernel.total_cost_spent
    events, errors, costs, choices = [], [], [], []
    for t, (x, y) in enumerate(train, start=1):
        receipt = agent.predict(x)
        source = _source(receipt)
        report = agent.settle(receipt, {"y": y})
        choices.append(source)
        errors.append(report["formal_errs"]["y"])
        costs.append(agent.kernel.total_cost_spent - start)
        for action in ("promoted", "consolidated", "demoted", "woken"):
            for node in report[action]:
                nd = agent.graph.nodes.get(node)
                events.append(dict(t=t, action=action, node=node,
                                   expr=nd.display() if nd is not None else None))
    first10 = next((i + 1 for i in range(len(errors) - 9) if max(errors[i:i+10]) < 0.05), None)
    held = _frozen(agent, test)
    first_prior = next((i + 1 for i, key in enumerate(choices) if key.split("+")[0] in prior), None)
    final_prior_hits = sum(n for key, n in held["sources"].items() if key.split("+")[0] in prior)
    return dict(held=held, first10_start=first10, cost_to_confirm=costs[first10 + 8] if first10 else None,
                early32_mae=mean(errors[:32]), cost32=costs[31], final32_mae=mean(errors[-32:]),
                total_cost=costs[-1], prior_first_used=first_prior, prior_final_hits=final_prior_hits,
                prior_wakes=[e for e in events if e["action"]=="woken" and e["node"] in prior],
                prior_end={k: agent.graph.nodes[k].status for k in prior if k in agent.graph.nodes},
                active={k: n.display() for k, n in agent.graph.active_nodes("y").items()},
                events=events, choices=choices, errors=errors)


def _run(seed):
    def new():
        return UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",),
                                       activity_config=ActivityConfig(), seed=seed)
    cols = np.random.default_rng(seed + 11_000).permutation(6).tolist()
    def stream(k, n, task):
        return _data(seed + k * 1000, cols, n, task)
    agent = new()
    a = _phase(agent, stream(21, 170, "A"), stream(31, 128, "A"))
    # Track the exact rule(s) selected by frozen A, not every incidental hypothesis.
    old = sorted({k.split("+")[0] for k in a["held"]["sources"]} & set(a["active"]))
    # Oracle diagnostic ONLY: hide pre-switch rows from the editor's fit matrices.
    # The graph and the kernel's evaluation/wake logic retain the original history.
    split = pickle.loads(pickle.dumps(agent))
    boundary = split.graph.history[-1].step
    build = edits._build_history_matrices

    def recent(history, *args, **kwargs):
        return build([row for row in history if row.step > boundary], *args, **kwargs)

    with patch.object(edits, "_build_history_matrices", recent):
        segmented_b = _phase(split, stream(22, 170, "B"), stream(32, 128, "B"), old)
    b = _phase(agent, stream(22, 170, "B"), stream(32, 128, "B"), old)
    train, test = stream(23, 170, "A"), stream(33, 128, "A")
    # Preserve all B knowledge, alternative A hypotheses and the scheduler.
    # Archive only the dormant nodes which actually supplied A's predictions.
    disabled = pickle.loads(pickle.dumps(agent))
    removed = sorted(set(old) & set(disabled.graph.dormant_nodes("y")))
    for nid in removed:
        disabled.graph.nodes[nid].status = "archived"
    disabled.graph.invalidate_topo()
    ablated = _phase(disabled, train, test, old)
    warm = _phase(agent, train, test, old)
    cold = _phase(new(), train, test)
    cold_b = _phase(new(), stream(22, 170, "B"), stream(32, 128, "B"))
    return dict(seed=seed, columns=cols, initial=a, old=old, intervening=b, returning=warm,
                removed=removed, ablated=ablated, cold=cold, cold_b=cold_b, segmented_b=segmented_b)


def _summary(rows):
    result = {}
    for key in ("initial", "intervening", "cold_b", "segmented_b", "returning", "ablated", "cold"):
        group = [r[key] for r in rows]
        hits = [g for g in group if g["first10_start"] is not None]
        result[key] = dict(
            held_mae=mean(g["held"]["mae"] for g in group),
            held_solved=sum(g["held"]["mae"] < 0.05 for g in group),
            first10_reached=len(hits),
            first10_start=mean(g["first10_start"] for g in hits) if hits else None,
            cost_to_confirm=mean(g["cost_to_confirm"] for g in hits) if hits else None,
            early32_mae=mean(g["early32_mae"] for g in group),
            cost32=mean(g["cost32"] for g in group),
            total_cost=mean(g["total_cost"] for g in group),
        )
    result["retention"] = dict(
        solved_both=sum(max(r["initial"]["held"]["mae"],r["intervening"]["held"]["mae"]) < .05 for r in rows),
        old_reawakened=sum(bool(r["returning"]["prior_wakes"]) for r in rows),
        old_used_on_all_held=sum(r["returning"]["prior_final_hits"] == 128 for r in rows),
        old_used_on_any_held=sum(r["returning"]["prior_final_hits"] > 0 for r in rows),
        old_hits=sum(r["returning"]["prior_final_hits"] for r in rows),
        ablated_old_hits=sum(r["ablated"]["prior_final_hits"] for r in rows),
        ablation_complete=sum(bool(r["old"]) and r["old"] == r["removed"] for r in rows),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(211,219)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/capability/return.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run, args.seeds))
    summary = _summary(rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
