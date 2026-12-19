"""Count proposals, factual labels and actual actions separately on the same stream.

Only the probe knows task names. No metric or withheld outcome enters training.
Run with python -m probes.architecture_flow_audit from the repository root.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from core.arch.search_monitor import SearchMonitorConfig
from core.arch.stage_forecast import StageForecastConfig
from core.arch.stage_recall import StageRecallConfig
from core.arch.trajectory_feedback import validated
from probes.stage_guidance_transfer import ROOT, build_transfer_system


CASES = (("Flappy", 18701), ("Flappy", 21101), ("DelayedCartPole", 18701),
         ("DelayedCartPole", 21101), ("RegimePointMass", 18301), ("PointMassGoal", 21501))
MODES = ("current", "observe", "boundary")


def build(task, seed, mode):
    extra = {}
    if mode != "current":
        extra.update(search_monitor=SearchMonitorConfig(reflection=True, reflection_incremental=True),
                     stage_forecasts=StageForecastConfig(), stage_recall=StageRecallConfig(shadow_only=True))
    if mode == "boundary":
        extra["use_boundary_rules"] = True
    return build_transfer_system(task, seed, "review", stage_value_mode="validated",
                                 stage_event_horizons=(6, 16, 32, 64), **extra)


def collect(system, reads):
    """Observe actual planner calls. Do not synthesize a plan for exploration."""
    tree, bridge = system.experience_tree, system.stage_bridge
    start = len(tree.frames)
    counts, switches = Counter(), []
    act = system.policy.act
    observe = bridge.observe_step

    def check_gap(obs, next_obs, signal, done, **kwargs):
        hits = observe(obs, next_obs, signal, done, **kwargs)
        if not (done or hits or bridge.demand):
            # Query a dormant state without installing the suggested demand.
            candidate = bridge.plan_stage(bridge._current_stage, observation=next_obs)
            counts.update(empty=1, available=int(candidate is not None),
                          available_credit=int(bool(candidate) and bridge._credit_weight(candidate) > 0))
        return hits

    def choose(state, history):
        demand = bridge.demand
        weight = float(bridge._credit_weight(demand)) if demand else 0.
        action = act(state, history=history)
        plan = system.policy.last_plan
        c = plan.components
        changed = int(action) != int(c["local_action"])
        counts.update(plans=1, requests=int(demand is not None), credited=int(weight > 0),
                      bonus=int(c["stage_bonus"] != 0), progress=int("stage_progress" in c),
                      progress_change=int(c.get("stage_progress_change", 0)),
                      monitor_control=int(c.get("monitor_controlled", 0)),
                      continuation_change=c["continuation_change"], changes=int(changed))
        if changed:
            switches.append(dict(index=len(tree.frames), action=int(action), local=int(c["local_action"]),
                                 target=demand.stage_signal if demand else None, weight=weight,
                                 bonus=c["stage_bonus"], gap=c["local_cost_gap"]))
        return action

    def trace(name, fn):
        def wrapped(*args, **kwargs):
            reads[name] += 1
            return fn(*args, **kwargs)
        return wrapped

    memory = bridge.event_memory
    with ExitStack() as stack:
        for obj, name in ((memory, "event"), (memory.trends, "trend")):
            stack.enter_context(patch.object(obj, "forecast", trace(name, obj.forecast)))
        stack.enter_context(patch.object(system.policy, "act", choose))
        stack.enter_context(patch.object(bridge, "observe_step", check_gap))
        rows = system.collect_round()
    assert start + len(rows) == len(tree.frames)
    for change in switches:
        frame = tree.frames[change["index"]]
        assert (frame.action, frame.local_action) == (change["action"], change["local"])
        change.update(episode=frame.episode, step=frame.step, cut=frame.cut)
    for i, r in enumerate(rows, start):
        f = tree.frames[i]
        assert (f.stage_outcomes or []) == r.info.get("stage_outcomes", [])
        counts["issued_outcomes"] += len(f.stage_outcomes or ())
        assert (f.episode, f.step, f.action, f.done) == (r.episode, r.step, r.action, r.signal.done)
        assert np.array_equal(f.before, r.obs) and np.array_equal(f.after, r.next_obs)
        counts.update(frames=1, terminal=int(f.done), predictions=int(f.prediction is not None),
                      circuit=int("circuit_values" in r.info), cuts=int(f.cut is not None and not f.done))
        rule = r.info.get("rule_feedback")
        if rule is not None:
            chosen = rule["selected"]
            counts.update(rule_labels=1, rule_selected=int(bool(chosen)),
                          rule_applied=int(any(x["applied"] for x in chosen.values())),
                          property_selected=int(any("property" in x for x in chosen.values())),
                          rule_gain=rule["baseline_mse"] - rule["mse"])
    return rows, counts, switches


def features(s, encoded):
    p, bank = s.value.feature_provider, s.node_bank
    kept = set(s.value.feature_extractor.keep_cols)
    assert not p.max_regions and not p.normalize
    end = p.node_feature_dim
    concepts = end - bank.concept_capacity
    rc = concepts - p.circuit_features * len(p.feature_nodes)
    edges = set(range(rc)) - set(p.core_feature_indices)
    states = [r.state for r in encoded]
    raw = p.transform_batch(np.stack([x.as_array() for x in states]), circuits=p.snapshot_batch(states))
    m = bank.circuit_field.coupling_matrix(p.feature_nodes, s.edge_bank)
    return dict(edges=len(edges), varying_edges=int(np.count_nonzero(np.ptp(raw[:, sorted(edges)], axis=0))),
                selected_edges=len(edges & kept), circuits=concepts-rc,
                selected_circuits=len(kept & set(range(rc, concepts))),
                selected_concepts=len(kept & set(range(concepts, end))),
                upper=int(np.count_nonzero(np.triu(m, 1))), lower=int(np.count_nonzero(np.tril(m, -1))),
                bound=sum(r.binding is not None for r in s.world.rule_bank.learners))


def snapshot(s):
    b, tree = s.stage_bridge, s.experience_tree
    schema = b.cut_schema()
    valid = Counter(level for level, _, _, _ in validated(tree.trajectory, schema))
    return dict(schema=schema[:12], schema_matches=tree.trajectory["schema"] == schema,
                frame_heads={k: v["count"] for k, v in tree.trajectory["frames"].items()},
                stage_heads={k: v["count"] for k, v in tree.trajectory["stages"].items()},
                valid=dict(valid), continuation=len(s.planner.continuation_demands),
                roots=len(s.world.concepts.roots) if s.world.concepts else 0,
                registered=len(s.node_bank.derived_nodes), qualified=bool(s.stage_entry_shadow.qualified),
                rules=sum(len(x.active()) for x in s.world.rule_bank.learners),
                conditions=len(b.exit_conditions), passages=len(tree.passages),
                segments=len(b.memory.segments) if b.memory else 0,
                trends=sorted(b.event_memory.trends.live), event=b.event_memory.trial is not None,
                outcome_review=b.event_memory.report.get("outcome_review", {}),
                within=b.diagnostics()["within_passage_forecasts"],
                mc_tails=getattr(s.value.field, "mc_tails", {}),
                progress=b.progress.diagnostics(), rule_allowed=s.world.rule_bank.control.allowed())


def memory_check(s, data):
    tree, b = s.experience_tree, s.stage_bridge
    views = {"formal": b.memory, **b.event_memory.trends.memories}
    result = {}
    columns = tuple(range(s.encoder.dim))
    for key, view in views.items():
        if view is None:
            continue
        c = Counter()
        for i, part in enumerate(view.segments):
            indices = view.frame_indices(tree, i)
            ref = np.stack([data[j].obs for j in indices])
            assert np.array_equal(ref, view.recall(tree, i, columns))
            last = tree.frames[indices.stop - 1]
            c.update(segments=1, nonterminal=int(not last.done),
                     absent_cut=int(not last.done and last.cut is None))
        result[str(key)] = c
    return result


def permissions(s, seed, pairs):
    """Use each built-in procedure once. Do not stack grants across reviews."""
    result = {}
    rules = s.world.rule_bank
    monitor = s.planner.search_monitor

    def counters():
        return (len(s.experience_tree.frames), monitor.settled, monitor.reflection.settled,
                *(r.clock for r in rules.learners))

    before = counters()
    for i, method in enumerate((s.review_stage_progress_control, s.review_world_rule_control,
                                s.review_search_control)):
        start = 12000000 + 100000*i + seed
        report = method(seed_base=start, pairs_per_window=pairs)
        assert counters() == before
        result[method.__name__] = {k: report[k] for k in ("approved", "reason", "windows") if k in report}
        s.stage_bridge.progress.control = False
        rules.control.approved_version = monitor.reflection.approved_version = None
    return result


def run(job):
    task, seed, mode, rounds, pairs, worlds = job
    s = build(task, seed, mode)
    cfg, digest = s.config, sha256()
    data, checks = [], []
    reads = Counter()
    for i in range(rounds):
        s.begin_training_round()
        if i:
            s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows, counts, switches = collect(s, reads)
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        encoded = s.fit(data)
        terminal = {r.episode for r in rows if r.signal.done}
        counts["open_episodes"] = len({r.episode for r in rows} - terminal)
        counts["open_frames"] = sum(r.episode not in terminal for r in rows)
        checks.append(dict(round=i+1, digest=digest.hexdigest(), counts=counts, switches=switches,
                           model=snapshot(s), features=features(s, encoded)))
    result = dict(task=task, seed=seed, mode=mode, rounds=checks, read_calls=dict(reads),
                  recall=memory_check(s, data))
    if s.planner.search_monitor:
        monitor = s.planner.search_monitor
        forecasts = s.planner.stage_forecasts
        result.update(operations=s.operation_monitor.report(), beam=s.beam_monitor.report(),
                      monitor={k: getattr(monitor, k) for k in ("settled", "planned", "controlled", "tied")},
                      reflection=dict(settled=monitor.reflection.settled,
                                      active={m.target: m.active() for m in monitor.reflection.learners.values()}),
                      forecast=dict(counts=dict(forecasts.counts),
                                    scores={str(k): dict(v) for k, v in forecasts.scores.items()}))
    if pairs and mode == "observe":
        result["permissions"] = permissions(s, seed, pairs)
    if worlds and mode in ("current", "boundary"):
        result["heldout"] = s.evaluate(worlds, seed_base=9_300_000+seed, details=True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--review-pairs", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--out", default="architecture_flow.json")
    args = parser.parse_args()
    if min(args.jobs, args.rounds) < 1:
        parser.error("positive jobs and rounds required")
    if args.review_pairs != 0 and not 2 <= args.review_pairs <= 24:
        parser.error("use 0 or 2 to 24 pairs for disjoint review ranges")
    jobs = [(task, seed, mode, args.rounds, args.review_pairs, args.worlds)
            for task, seed in CASES for mode in args.modes]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, jobs))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/args.out).write_text(json.dumps(runs, ensure_ascii=False, allow_nan=False,
                                          indent=2, default=lambda x: x.item()), encoding="utf8")
    for r in runs:
        print(r["task"], r["seed"], r["mode"], r["rounds"][-1]["digest"][:12],
              sum(f["counts"].get("changes", 0) for f in r["rounds"]), "action changes")
