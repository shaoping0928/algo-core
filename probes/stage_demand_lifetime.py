"""Audit stage evidence in frozen architecture_learning_trace runs.

Only archived training frames are used for fitting. Evaluation states are
read after fitting, to count gates independently (including overlaps).
"""
import argparse
from collections import Counter, defaultdict
from copy import copy
import json
from pathlib import Path

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.stage_bridge import EvidenceKey
from core.arch.stage_dynamics import exit_conditions
from core.arch.stage_feedback import GoalTrace, WiringBelief, settle
from core.arch.stage_memory import build_passage_memory
from core.arch.stage_rule_memory import boundaries
from probes.architecture_cross_task_regression import CAPS
from probes.check_exit_conditions import fitted_concepts
from probes.replay_stage_evidence import replay


def restore_credit(trace, memory):
    """Replay only applied updates. Never pool similar but different keys."""
    beliefs = {}
    rows = {r["index"]: r for r in trace["settlements"]}
    for p in memory["passages"]:
        s = p.get("settlement")
        if not s or not s["applied"]:
            continue
        e = rows[p["stop"] - 1]
        assert e["applied"] and e["source"] == s["source"] and e["target"] == s["target"]
        key = EvidenceKey(**{k: s[k] for k in EvidenceKey._fields})
        # Each key has one destination. Use a local ID for this destination.
        goal = GoalTrace(1, 0., tuple(s["required"]), s["action"], tuple(s["required"]),
                         tuple(e["observed"]), 1 if e["pain"] <= .5 else None, 1.)
        post, update = settle(beliefs.get(key, WiringBelief()), goal, rate=.25, clip=1.)
        assert update.reason == s["reason"] and update.value_delta == s["delta"]
        first = post.factor_of(1, key.factor)
        assert ([first.support, first.credit] if first else None) == e["posterior"]
        beliefs[key] = post
    return beliefs


def fit(memory, stop, window, b=None):
    if b is None:
        b = StageBridge(reward_mode="first", action_contrast=True)
    rows = [Transition(np.array(f["before"]), f["action"], np.array(f["after"]),
                      Signal(f["reward"], f["pain"], f["done"]), f["episode"], f["step"])
           for f in memory["frames"][max(0, stop-window):stop]]
    b.fit(rows, concepts=fitted_concepts(memory, stop))
    return b, rows


def stage_key(b, src):
    b._current_stage = src
    b.demand = b.plan_stage(src)
    return b.return_key()


def promotion(b):
    """Count source-level data bottlenecks under the deployed episode split."""
    sources = defaultdict(list)
    for seg in b.memory.segments:
        sources[seg.source].append(seg)
    stats = Counter()
    for src, items in sources.items():
        episodes = sorted({p.trajectory_index for p in items})
        split = episodes[int(.7 * len(episodes))]
        train = [p for p in items if p.trajectory_index < split]
        if len(train) < 2 * b.min_support or len(items) - len(train) < 2:
            status = "small_split"
        elif len({p.key_signal for p in train}) < 2:
            status = "one_train_exit"
        elif len({p.key_signal for p in items if p.trajectory_index >= split}) < 2:
            status = "one_validation_exit"
        elif not any(source == src for source, dst in b.exit_conditions):
            status = "no_validated_rule"
        elif not b._stage_edges.get(src):
            status = "no_supported_safe_edge"
        else:
            status = "available"
        stats[status] += 1
    return stats


def following_gain(b, key, rule, frames):
    """Score with the exact frozen rule and its original training prior."""
    items = [p for p in b.memory.segments if p.source == key[0]]
    episodes = sorted({p.trajectory_index for p in items})
    split = episodes[int(.7 * len(episodes))]
    prior = np.mean([p.key_signal == key[1] for p in items if p.trajectory_index < split])
    grouped = defaultdict(list)
    for f in frames:
        grouped[f["episode"]].append(Transition(
            np.array(f["before"]), f["action"], np.array(f["after"]),
            Signal(done=f["done"]), f["episode"], f["step"]))
    ids = tuple(range(b._ext_dim))
    traj = b._gated_trajectories(b._build_trajectories(grouped, ids))
    history = build_passage_memory(traj, b.admitted, ids)
    fresh = [p for p in history.segments if p.source == key[0]]
    if not fresh:
        return dict(n=0)
    y = np.array([p.key_signal == key[1] for p in fresh], dtype=float)
    observations = np.array([[v for _, v in traj[p.trajectory_index].steps[p.stop-1].readings]
                             for p in fresh])
    x = b._condition_inputs(observations)
    pred = rule.probability(x)
    return dict(n=len(fresh), positives=int(y.sum()), held=int(rule.match(x).sum()),
                prior=float(prior), gain=float(np.mean((y-prior)**2 - (y-pred)**2)))


def shared_only(b, rows, following):
    """Run the same admission test with raw/projection columns excluded."""
    if b._shared is None:
        return []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.episode].append(row)
    traj = b._build_trajectories(grouped, tuple(range(b._ext_dim)))
    width = b._condition_width
    candidates = exit_conditions(b.memory.segments, traj, width, set(range(width)),
                                 b.min_support, features=b._shared)
    pairs = []
    for key, rule in candidates.items():
        other = b.exit_conditions.get(key)
        pairs.append(dict(source=key[0], target=key[1], support=rule.validation_size,
                          shared_gain=rule.validation_gain,
                          next_round=following_gain(b, key, rule, following) if following else None,
                          deployed_gain=other.validation_gain if other else None,
                          promoted=any(col >= width for col in other.members) if other else False))
    return pairs


def snapshot(b, rows, following):
    width = b._condition_width
    return dict(schema=b.cut_schema(), promotion=dict(promotion(b)),
                shared_only_rules=shared_only(b, rows, following),
                shared_roots=len(b._shared.roots) if b._shared else 0,
                rules=len(b.exit_conditions),
                shared_rules=sum(any(col >= width for col in r.members)
                                 for r in b.exit_conditions.values()),
                pairs=sum(bool(r.extra) for r in b.exit_conditions.values()),
                actionable=sum(map(len, b._stage_edges.values())),
                transition_counts=b.transition_counts)


def split_history(trace):
    ev = trace["evaluation"]
    by_world = defaultdict(list)
    for event in ev["metrics"]["stage_events"]:
        by_world[event["world"]].append(event)
    offset = 0
    for world in range(ev["world"], ev["world"] + len(ev["metrics"]["world_returns"])):
        events = by_world[world]
        length = next((e["step"] + 1 for e in events if e["done"]), CAPS[trace["task"]])
        source = "start"
        first = 0
        for e in events:
            stop = e["step"] + 1
            yield source, ev["history"][offset+first:offset+stop], e
            if e["hits"]:
                source = e["hits"][0]
            first = stop
        if first < length:
            yield source, ev["history"][offset+first:offset+length], None
        offset += length
    assert offset == len(ev["history"])


def evidence(key, beliefs, b):
    same = [k for k in beliefs if (k.source, k.target) == (key.source, key.target)]
    same_shape = [k for k in same if (k.factor, k.above, k.magnitude, k.pre_exit)
                  == (key.factor, key.above, key.magnitude, key.pre_exit)]
    schema = [k for k in same_shape if k.schema == key.schema]
    belief = beliefs.get(key, WiringBelief())
    factors = belief.factors
    return dict(same_route=len(same), same_primary_shape=len(same_shape),
                same_shape_and_schema=len(schema),
                exact=[dict(col=f.factor_id, support=f.support, credit=f.credit) for f in factors],
                verified=bool(factors) and all(f.support >= b.min_factor_support and f.credit > 0
                                               for f in factors))


def compare_boundaries(old, current, rows, events):
    """Count affected sources once, even for complementary destination labels."""
    sources = {e["source"] for e in events if e["status"] == "boundary_changed"}
    if not sources:
        return []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.episode].append(row)

    def segments(bridge):
        ids = tuple(range(bridge._ext_dim))
        traj = bridge._gated_trajectories(bridge._build_trajectories(grouped, ids))
        memory = build_passage_memory(traj, bridge.admitted, ids)
        return boundaries(memory.segments, sorted(grouped), grouped)

    left, right = segments(old), segments(current)
    details = []
    for src in sorted(sources):
        a, b = left[src], right[src]
        assert a != b
        if not b:
            kind = "source_missing"
        elif [(ep, dst) for ep, _, _, dst in a] == [(ep, dst) for ep, _, _, dst in b]:
            kind = "timing_only"
        else:
            kind = "exit_sequence_changed"
        same = sorted(set(a).intersection(b))
        details.append(dict(source=src, kind=kind, old=len(a), current=len(b),
                            same=len(same), labels=dict(Counter(row[-1] for row in same))))
    return details


def audit(trace, memory):
    rounds = []
    previous = {}
    continuity = Counter()
    persistent = "rule_memory" in trace["rounds"][0]
    partition = "partition_memory" in trace["rounds"][0]
    cursor = StageBridge(reward_mode="first", action_contrast=True, rule_memory=persistent,
                         partition_memory=partition)
    for i, trained in enumerate(trace["rounds"], 1):
        old = copy(cursor) if persistent else None
        stop = min(i, trace.get("held_stage_fit", i)) * 500
        if i <= trace.get("held_stage_fit", i):
            b, rows = fit(memory, stop, 2000, cursor)
        if persistent:
            assert json.loads(json.dumps(b.rule_memory.report)) == trained["rule_memory"]
        if partition:
            assert b.partition_memory.report == trained["partition_memory"]
        assert b.cut_schema() == trained["schema"]
        assert json.loads(json.dumps(b.diagnostics()["exit_conditions"])) == trained["exit_conditions"]
        rounds.append(snapshot(b, rows, memory["frames"][stop:stop+500]))
        if persistent and i <= trace.get("held_stage_fit", i):
            rounds[-1]["changed_sources"] = compare_boundaries(
                old, b, rows[-500:], trained["rule_memory"]["events"])
        active = {src: stage_key(b, src) for src in b.transition_counts}
        for src, key in previous.items():
            if not key:
                continue
            new = active.get(src)
            if new is None:
                reason = "absent"
            elif key == new:
                reason = "identical"
            elif (new.target, new.pre_exit) != (key.target, key.pre_exit):
                reason = "target_or_type"
            elif (new.factor, new.above, new.magnitude) != (key.factor, key.above, key.magnitude):
                reason = "primary_changed"
            elif key.schema != new.schema:
                reason = "schema_changed"
            else:
                reason = "threshold_or_expression"
            continuity[reason] += 1
        previous = active

    beliefs = restore_credit(trace, memory)
    groups = defaultdict(list)
    for source, rows, event in split_history(trace):
        key = stage_key(b, source)
        if event:
            assert event["target"] == (key.target if key else None)
            assert event["factor"] == (key.factor if key else None)
        groups[source].extend(rows)
    routes = []
    counts = Counter()
    for source, rows in groups.items():
        key = stage_key(b, source)
        entry = dict(source=source, frames=len(rows), key=key._asdict() if key else None)
        routes.append(entry)
        if not key:
            assert all(r["reason"] == "absent" for r in rows)
            counts["absent"] += len(rows)
            continue
        proof = evidence(key, beliefs, b)
        d = b.demand
        held = b.factor_satisfied(np.array([r["state"] for r in rows]))
        confident = d.confidence >= b.min_stage_confidence
        utility = b._demand_value()
        entry.update(proof, confidence=d.confidence, utility=utility, held=int(held.sum()),
                     kind="condition" if d.pre_exit else "pooled")
        counts[entry["kind"]] += len(rows)
        for flag, row in zip(held, rows):
            reasons = []
            if flag:
                reasons.append("held")
            if not confident:
                reasons.append("low_confidence")
            if not proof["verified"]:
                reasons.append("no_credit")
            if utility <= 0:
                reasons.append("no_utility")
            assert (reasons[0] == row["reason"] if reasons else
                    row["reason"] in ("same", "no_bonus", "changed")), (entry, row)
            counts["eligible"] += int(not reasons)
            counts["credit_only"] += int(reasons == ["no_credit"])
            counts["held_only"] += int(reasons == ["held"])
            counts["low_confidence_only"] += int(reasons == ["low_confidence"])
            counts["no_exact"] += int(not proof["exact"])
            counts.update(reasons)
    return dict(seed=trace["seed"], task=trace["task"], fits=rounds, continuity=dict(continuity),
                cut_replay=replay(trace, memory, cursor)["counts"] if "held_stage_fit" not in trace else None,
                eval_routes=routes, counts=dict(counts), historical_keys=len(beliefs))


def run(root):
    reports = []
    for path in sorted(root.glob("*/*/trace.json")):
        report = audit(json.loads(path.read_bytes()), json.loads(path.with_name("memory.json").read_bytes()))
        reports.append(report)
        print(report["seed"], report["counts"], flush=True)
    if not reports:
        raise ValueError("expected <seed>/<task>/trace.json under root")
    (root / "stage_demand_lifetime.json").write_text(json.dumps(reports, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
