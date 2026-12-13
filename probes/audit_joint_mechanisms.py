"""Audit --joint traces from actual actions. No outcomes feed back into training."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from core.arch import StageBridge
from core.arch.stage_bridge import EvidenceKey, PassageCredit
from probes.architecture_cross_task_regression import CAPS
from probes.architecture_learning_trace import trace_system
from probes.stage_demand_lifetime import fit, split_history


def inspect_source(b, src, states, stats, examples, offset):
    """Apply both credit denominators at the same decision, before settling it."""
    b._current_stage = src
    b.demand = d = b.plan_stage(src)
    n = len(states)
    stats["decisions"] += n
    if not n or d is None:
        return d
    if d.source_stage is None:
        stats["pooled"] += n
        return d
    assert src == d.source_stage
    edge = next(e for e in b._stage_edges[src] if e.dst_stage == d.stage_signal)
    credit = b.passage_credit.get(b.return_key(), PassageCredit())
    stats["specific"] += n
    if d.confidence >= 1.:
        stats["confidence_one"] += n
    if credit.realized < b.min_factor_support:
        stats["insufficient"] += n
        return d
    declared = credit.weight(edge.success_prob, b.min_factor_support)
    applied = b._credit_weight(d)
    stats["verified"] += n * int(declared > 0)
    stats["positive_credit"] += n * int(applied > 0)
    if applied > 0 and b._low_return(d.stage_signal):
        stats["positive_but_guarded"] += n
    if declared > 0 and not applied:
        stats["mismatch"] += n
        missing = ~b.factor_satisfied(np.asarray(states))
        useful = d.confidence >= b.min_stage_confidence and b._demand_value() > 0
        guard = b._low_return(d.stage_signal)
        stats["unheld"] += int(missing.sum())
        stats["useful_unheld"] += int(missing.sum()) * int(useful)
        eligible = int(missing.sum()) if useful and not guard else 0
        stats["otherwise_eligible"] += eligible
        label = "eligible" if eligible else "also_blocked"
        if label not in examples:
            examples[label] = dict(passage_start=offset, route=b.return_key()._asdict(),
                                   confidence=d.confidence, baseline=edge.success_prob,
                                   safe=edge.safe_support, total=edge.source_support,
                                   credit=asdict(credit), verified_weight=declared,
                                   live_weight=applied, return_guard=guard,
                                   arrival_stats=b._arrival_stats.get(d.stage_signal),
                                   utility=b._demand_value(), missing=int(missing.sum()))
    return d


def replay(trace, memory):
    b = StageBridge(reward_mode="first", action_contrast=True, rule_memory=True,
                    partition_memory=True, prefer_validated_factor=True,
                    guard_stage_return=True, split_credit=True)
    events = {e["index"]: e for e in trace["settlements"]}
    frames = memory["frames"]
    train, examples, totals = Counter(), {}, Counter()
    for i, r in enumerate(trace["rounds"]):
        block = Counter()
        stop = (i+1)*500
        for p in memory["passages"]:
            if not stop-500 <= p["first"] < stop:
                continue
            assert p["stop"] <= stop
            rows = frames[p["first"]:p["stop"]]
            states = [x["before"] for x in rows if x["local_action"] is not None]
            d = inspect_source(b, p["source"], states, block, examples, p["first"])
            assert all((x["demand"], x["factor"]) ==
                       ((d.stage_signal, d.factor_id) if d else (None, None)) for x in rows)
            s = p.get("settlement")
            if not s:
                continue
            e = events[p["stop"] - 1]
            key = EvidenceKey(**{k: s[k] for k in EvidenceKey._fields})
            assert key == b.return_key()
            totals["settlements"] += 1
            totals["wired"] += int(e["wired"])
            if d.source_stage == p["source"] and s["required"]:
                realized = set(s["required"]).issubset(e["observed"])
                arrived = e["pain"] <= .5 and p["target"] == d.stage_signal
                prior = b.passage_credit.get(key, PassageCredit())
                b.passage_credit[key] = prior.observe(realized, arrived)
                totals["attempts"] += 1
                totals["realized"] += int(realized)
                totals["arrivals"] += int(realized and arrived)
        assert block["decisions"] == r["usage"].get("decisions", 0)
        assert block["positive_credit"] == r["usage"].get("positive_credit", 0)
        train.update(block)
        fit(memory, stop, 2000, b)
        assert len(b.passage_credit) == r["passage_credit_keys"]
        assert b.partition_memory.report == r["partition_memory"]
        assert json.loads(json.dumps([asdict(e) for edges in b._stage_edges.values()
                                      for e in edges])) == r["edges"]
    frozen, evidence = Counter(), {}
    for src, rows, event in split_history(trace):
        inspect_source(b, src, [r["state"] for r in rows], frozen, evidence, frozen["decisions"])
    assert frozen["decisions"] == len(trace["evaluation"]["history"])
    assert frozen["positive_credit"] == trace["evaluation"]["usage"].get("positive_credit", 0)
    assert totals["settlements"] == len(events) == len(trace["settlements"])
    train_usage = sum((Counter(r["usage"]) for r in trace["rounds"]), Counter())
    frozen_usage = trace["evaluation"]["usage"]
    for stats, usage in [(train, train_usage), (frozen, frozen_usage)]:
        assert stats["pooled"] == usage.get("unmatched_source", 0)
        assert stats["specific"] == usage.get("conditional", 0)
    return dict(seed=trace["seed"], task=trace["task"], train=train, frozen=frozen,
                train_usage=train_usage, frozen_usage=frozen_usage,
                totals=totals, examples=examples, frozen_examples=evidence)


def check_fast_updates(task, seed, memory):
    """Independent two-round restart. Verify the exact actions before comparing counters."""
    system = trace_system(task, seed, joint=True)
    bank, cfg = system.value, system.config
    assert bank.fast_head is not None and bank.fast_risk_head is not None
    rows, snapshots = [], []
    for i in range(2):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows.extend(system.collect_round(cfg.steps_per_round))
        before_fit = [bank.fast_steps, bank.fast_risk_steps]
        system.fit(rows)
        assert all(r.action == f["action"] and np.array_equal(r.obs, f["before"])
                   for r, f in zip(rows, memory["frames"][:len(rows)], strict=True))
        snapshots.append(dict(steps=len(rows), collected=before_fit,
                              fitted=[bank.fast_steps, bank.fast_risk_steps],
                              nonzero=[int(np.count_nonzero(h.weights))
                                       for h in (bank.fast_head, bank.fast_risk_head)]))
    return snapshots


def worlds(task, evaluation):
    start = 0
    metrics = evaluation["metrics"]
    terminal = {e["world"]: e["step"]+1 for e in metrics["stage_events"] if e["done"]}
    for i, reward in enumerate(metrics["world_returns"]):
        world = evaluation["world"] + i
        length = terminal.get(world, CAPS[task])
        rows = evaluation["history"][start:start+length]
        assert len(rows) == length
        yield world, rows, reward
        start += length
    assert start == len(evaluation["history"])


def paired(trace):
    ev = trace["evaluation"]
    off = dict(trace["without_virtual"], world=ev["world"])
    result = []
    for (w, on, a), (v, other, b) in zip(worlds(trace["task"], ev), worlds(trace["task"], off), strict=True):
        assert w == v
        row = dict(world=w, steps=len(on), without_steps=len(other), reward=a, without_reward=b)
        for i, (x, y) in enumerate(zip(on, other)):
            assert x["state"] == y["state"]
            if x["choice"] != y["choice"]:
                row.update(first=i, choice=x["choice"], without_choice=y["choice"],
                           state=x["state"], reason=x["reason"])
                break
        else:
            assert a == b and len(on) == len(other)
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-fast", action="store_true",
                        help="Reproduce the first two training rounds once per task.")
    args = parser.parse_args()
    output = []
    for p in sorted(args.root.glob("*/*/trace.json")):
        trace = json.loads(p.read_bytes())
        assert trace["joint"]["stage_split_credit"]
        memory = json.loads(p.with_name("memory.json").read_bytes())
        row = replay(trace, memory)
        if args.check_fast and not any(r["task"] == row["task"] for r in output):
            row["fast"] = check_fast_updates(row["task"], row["seed"], memory)
        row["virtual_pairs"] = paired(trace)
        output.append(row)
        print(row["seed"], dict(row["frozen"]))
    if not output:
        raise ValueError("no joint traces found")
    (args.root / "audit.json").write_text(json.dumps(output, indent=2), encoding="utf8")
