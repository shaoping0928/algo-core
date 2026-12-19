"""Paired frozen stage-guidance checks on the fixed four-round audit.

Run `python -m probes.stage_guidance_check` for the two independent memory
switches. Add the review arm separately using `--arms review --reference
results/feedback_integrity/rule_context/stage_guidance_check.json`.
Both training and evaluation reuse flappy_exploration_check. No target-
specific information reaches fit, scoring, selection or validation.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch.score_policy import ScorePolicy
from probes import flappy_exploration_check as check


ROOT = Path("results/feedback_integrity/rule_context")
ARMS = {
    "original": {},
    "partition": dict(stage_partition_memory=True),
    "rules": dict(stage_rule_memory=True),
    "both": dict(stage_partition_memory=True, stage_rule_memory=True),
    "review": dict(stage_partition_memory=True, stage_rule_memory=True, stage_demand_review=True),
}


def inspect_fit(bridge):
    partition, rules = bridge.partition_memory, bridge.rule_memory
    events = rules.report.get("events", []) if rules else []
    schema = bridge.cut_schema()
    return dict(schema=schema, partition=dict(partition.report) if partition else None,
                rules=Counter(e["status"] for e in events),
                held=sum(bool(e.get("held")) for e in events), conditions=len(bridge.exit_conditions),
                routes=len(bridge._route_beliefs),
                same_partition=sum(k.schema == schema for k in bridge._route_beliefs))


def branch_costs(layer):
    """Measure effective score changes between the best paths for each root.

    Compare before/after pricing on the same final candidates before pruning.
    The planner's separate full local replay detects earlier pruning effects.
    """
    first, costs, local, pain, raw = layer
    groups = [first == a for a in np.unique(first)]
    assert len(groups) == 2
    before = [float(local[ix].min()) for ix in groups]
    after = [float(costs[ix].min()) for ix in groups]
    lift = np.subtract(before, after)
    gap = float(before[1] - before[0])
    advantage = float(lift[1] - lift[0])
    return dict(before=before, after=after, lift=lift.tolist(), gap=gap, advantage=advantage,
                any_effect=bool(np.any(local != costs)), any_unsafe=bool(np.any((raw > 0) & (pain >= .99))),
                on_best=bool(np.any(lift)), favors_loser=bool(abs(advantage) > 1e-12 and gap * advantage > 0),
                flips=bool(np.argmin(before) != np.argmin(after)))


def run(job):
    seed, arm, trace_training = job
    build = check.audit.build_search_system
    fits, eval_trace, training = [], Counter(), Counter()
    routes, contests = Counter(), []
    planning, facts = {}, []

    def construct(*args, **kwargs):
        system = build(*args, **kwargs, **ARMS[arm])
        bridge = system.stage_bridge
        fit, act, stage_bonus = system.fit, system.policy.act, bridge.stage_bonus
        planner = system.policy.planner
        aggregate, prune = ScorePolicy.score, type(planner)._prune_indices
        calls, layers, latest = [], [], []

        def score_cost(policy, *a, **kw):
            result = aggregate(policy, *a, **kw)
            if len(fits) == 4 or trace_training:
                latest[:] = [result[0], result[1], a[0], a[5]]
            return result

        def prune_layer(instance, cost, first, actions, **kw):
            if instance is planner and (len(fits) == 4 or trace_training):
                assert np.array_equal(cost, latest[0])
                layers.append((first, *latest))
            return prune(instance, cost, first, actions, **kw)

        def fit_round(*a, **kw):
            if trace_training:
                before = len(facts)
                for index, frame in enumerate(system.experience_tree.frames[before:], start=before):
                    record = planning.get(index)
                    assert record is None or record["choice"] == frame.action
                    facts.append(dict(index=index, episode=frame.episode, step=frame.step, action=frame.action,
                                      obs=list(frame.before), planning=record))
            result = fit(*a, **kw)
            fits.append(inspect_fit(bridge))
            return result

        def score(states):
            values = stage_bonus(states)
            calls.append((bool(np.any(values)), bool(np.ptp(values)) if len(values) else False))
            return values

        def choose(state, history):
            recorded = eval_trace if len(fits) == 4 else training
            recorded["planned"] += 1
            demand = bridge.demand
            if demand is not None:
                recorded["demand"] += 1
                weight = bridge._credit_weight(demand)
                recorded["credit_pass"] += int(weight > 0.)
                key = bridge.return_key(demand)
                exact = key in bridge._route_beliefs
                recorded["exact"] += int(exact)
                if recorded is eval_trace:
                    item = bridge.factor_evidence(demand)
                    label = "pass" if weight > 0 else (
                        "unseen" if not exact else "missing" if item is None else
                        "support" if item.support < bridge.min_factor_support else
                        "credit" if item.credit <= 0 else "other")
                    routes[(key, label)] += 1
            calls.clear()
            layers.clear()
            if recorded is training and trace_training and demand is not None:
                info = dict(value=bridge._demand_value(), confidence=demand.confidence, utility=demand.utility,
                            source=demand.source_stage, default=demand is bridge._default_demand,
                            held=bool(bridge.factor_satisfied(state.as_array()[None])[0]))
            choice = act(state, history=history)
            scores = system.policy.last_plan.components
            recorded["scored"] += int(bool(calls) and demand is not None)
            recorded["empty_calls"] += int(bool(calls) and demand is None)
            recorded["candidate_bonus"] += int(any(x for x, _ in calls))
            recorded["candidate_spread"] += int(any(x for _, x in calls))
            recorded["winner_bonus"] += int(scores["stage_bonus"] != 0.)
            recorded["changed"] += int(scores["local_action"] != choice)
            if recorded is eval_trace and any(x for x, _ in calls):
                # The first sweep contains the proposal, even when the planner
                # retries locally. A copied shadow planner is excluded above.
                costs = branch_costs(layers[planner.horizon - 1])
                costs.update(index=recorded["planned"]-1, winner=int(choice),
                             local_replay=int(scores["local_action"]))
                contests.append(costs)
            if recorded is training and trace_training:
                planning[len(system.experience_tree.frames)] = dict(
                    choice=int(choice), local=int(scores["local_action"]), details=info if demand else None,
                    route=key._asdict() if demand else None, weight=weight if demand else None,
                    candidate_bonus=any(x for x, _ in calls), winner_bonus=scores["stage_bonus"],
                    costs=branch_costs(layers[planner.horizon - 1]))
            return choice

        stack.enter_context(patch.object(system, "fit", fit_round))
        stack.enter_context(patch.object(bridge, "stage_bonus", score))
        stack.enter_context(patch.object(system.policy, "act", choose))
        stack.enter_context(patch.object(ScorePolicy, "score", score_cost))
        stack.enter_context(patch.object(type(planner), "_prune_indices", prune_layer))
        return system

    with ExitStack() as stack:
        stack.enter_context(patch.object(check.audit, "build_search_system", construct))
        report = check.run((seed, 0., "fixed", 5, 6))
    assert [r["epsilon"] for r in report["training"]] == [.4] * 4
    episodes = report["episodes"]
    assert len(fits) == 4 and len(episodes) == 12
    assert eval_trace["planned"] == sum(e["frames"] for e in episodes)
    assert eval_trace["changed"] == sum(e["stage_changed"] for e in episodes)
    return dict(seed=seed, arm=arm, switches=ARMS[arm], fits=fits, training=training,
                digest=report["digest"], evaluation=eval_trace, gates=report["gates"],
                routes=[dict(key=k._asdict(), gate=label, count=n) for (k, label), n in routes.items()],
                contests=contests, episodes=episodes, facts=facts)


def summarize(reports):
    summary = {}
    arms = list(dict.fromkeys(r["arm"] for r in reports))
    comparator = next((arm for arm in ("original", "both") if arm in arms), None)
    reference = {r["seed"]: r for r in reports if r["arm"] == comparator}
    for arm in arms:
        by_seed = [r for r in reports if r["arm"] == arm]
        episodes = [e for r in by_seed for e in r["episodes"]]
        paired = []
        if reference:
            for model in by_seed:
                baseline = reference[model["seed"]]
                for base, current in zip(baseline["episodes"], model["episodes"], strict=True):
                    assert current["world"] == base["world"]
                    paired.append(current["frames"] - base["frames"])
        totals = Counter()
        for row in by_seed:
            totals.update(row["evaluation"])
        contests = [c for r in by_seed for c in r.get("contests", ())]
        narrowed = [c["advantage"]/c["gap"] for c in contests
                    if c["favors_loser"] and abs(c["advantage"]) > 1e-12]
        cost_report = None
        if all("contests" in r for r in by_seed):
            cost_report = dict(
                any_effect=sum(c["any_effect"] for c in contests),
                action_difference=sum(abs(c["advantage"]) > 1e-12 for c in contests),
                helped_loser=len(narrowed), flips=sum(c["flips"] for c in contests),
                median_fraction=float(np.median(narrowed)) if narrowed else None,
                max_fraction=max(narrowed, default=None))
        summary[arm] = dict(
            episodes=len(episodes), mean_frames=float(np.mean([e["frames"] for e in episodes])),
            contact=sum(e["contact"] for e in episodes), cleared=sum(e["cleared"] for e in episodes),
            compared_with=comparator, costs=cost_report,
            wins=sum(x > 0 for x in paired), ties=paired.count(0), losses=sum(x < 0 for x in paired),
            evaluation=totals,
            gates=sum((Counter(r["gates"]) for r in by_seed), Counter()),
            partition=Counter(f["partition"]["status"] for r in by_seed for f in r["fits"] if f["partition"]),
            rules=sum((Counter(f["rules"]) for r in by_seed for f in r["fits"]), Counter()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", choices=list(ARMS), nargs="+",
                        default=["original", "partition", "rules", "both"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7301, 12101, 12301])
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--trace-training", action="store_true")
    parser.add_argument("--reference", type=Path,
                        help="reuse original and both arms from an earlier run")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        name = "stage_guidance_review.json" if "review" in args.arms else "stage_guidance_check.json"
        args.out = ROOT / name
    references = []
    if args.reference:
        if args.reference.resolve() == args.out.resolve():
            parser.error("write paired comparisons to a separate output")
        archived = json.loads(args.reference.read_text(encoding="utf8"))["rows"]
        for seed, arm in product(args.seeds, ("original", "both")):
            if arm not in args.arms:
                source, = [r for r in archived if r["seed"] == seed and r["arm"] == arm]
                assert source["switches"] == ARMS[arm]
                references.append(source)
    jobs = list(product(args.seeds, args.arms, [args.trace_training]))
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
        rows = references + list(pool.map(run, jobs))
    summary = summarize(rows)
    print(summary)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(rows=rows, summary=summary), indent=2,
                                   allow_nan=False, default=lambda v: v.item()), encoding="utf8")
