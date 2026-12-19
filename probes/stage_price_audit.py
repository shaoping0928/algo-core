"""Audit the source contrast, threshold and cost of fitted stage demands.

Keep all interventions in the probe. Reuse the transfer protocol, including
its same-checkpoint, zero-stage-weight control. Only real actions train.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import product
import json
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.arch import stage_bridge
from core.arch.stage_values import arrival_values
from probes import stage_guidance_transfer as transfer


def contrast(memory, trajectories, gamma):
    """Only change the comparison population, including for pooled estimates."""
    original = arrival_values(memory, trajectories, gamma)
    safe = SimpleNamespace(segments=tuple(s for s in memory.segments if s.reached))
    alternative = arrival_values(safe, trajectories, gamma)
    assert original[0].keys() == alternative[0].keys()
    counts = Counter()
    for s in memory.segments:
        if trajectories[s.trajectory_index].steps[-1].role == "terminal":
            counts[s.source, s.reached] += 1
    rows = []
    for key, item in original[0].items():
        src, dst = key
        other = alternative[0][key]
        assert (item.support, item.value) == (other.support, other.value)
        rows.append(dict(src=src, dst=dst, n=item.support, safe=counts[src, True],
                         failed=counts[src, False], value=item.value, advantage=item.advantage,
                         within_safe=other.advantage, survival=item.advantage - other.advantage))
    return original, alternative, rows


def margin(bridge, states):
    d = bridge.demand
    if d.condition:
        return d.condition.margin(bridge._condition_inputs(states))
    values = bridge.factor_values(states).astype(float)
    return values - d.threshold if d.above else d.threshold - values


def factual_suffix(frames, index, horizon):
    """Observed suffix after replanning. Never assign it to another action."""
    episode = frames[index].episode
    return [dict(step=f.step, action=f.action, after=f.after, cut=f.cut,
                 reward=f.reward, pain=f.pain) for f in frames[index:index + horizon]
            if f.episode == episode]


def collect(job):
    task, seed, arm, *extra = job
    watch = extra[0] if extra else ()
    watched = []
    build = transfer.build_search_system
    fits, interventions, systems = [], [], []
    counts = Counter()

    def prices(*args):
        original, alternative, rows = contrast(*args)
        fits.append(rows)
        return alternative if arm == "safe" else original

    def create(*args, **kwargs):
        if arm == "unit":
            kwargs["stage_bonus_weight"] = 1.
        if arm in ("split", "validated"):
            kwargs["stage_value_mode"] = arm
        system = build(*args, **kwargs)
        systems.append(system)
        planner, bridge = system.policy.planner, system.stage_bridge
        assert planner.step_stride == 1 and bridge.reward_mode == "first"
        if arm == "first_hop":
            bridge.stage_horizon = 1
        act, bonus = system.policy.act, bridge.stage_bonus
        prune = type(planner)._prune_indices
        calls, branches, levels = [], [], []
        planner.stage_action_sink = branches.append

        def sample(states):
            amount = bonus(states)
            frame = len(calls)
            calls.append((bool(amount.any()), margin(bridge, states)
                          if arm in ("base", "split", "validated") else None))
            # Cancel only the frame-specific discount, not the stage-path
            # discount, reward valuation, hazard cost or first-hit test.
            return amount / planner.gamma**frame if arm == "flat" else amount

        def layer(instance, cost, first_action, actions, **kw):
            if instance is planner and len(calls) > len(levels):
                levels.append(first_action.copy())
            return prune(instance, cost, first_action, actions, **kw)

        def choose(state, history):
            calls.clear()
            branches.clear()
            levels.clear()
            action = act(state, history=history)
            scores = system.policy.last_plan.components
            assert len(calls) <= planner.horizon
            if not bridge.read_only:
                if len(system.experience_tree.frames) in watch:
                    from hashlib import sha256
                    frames = system.experience_tree.frames
                    prefix = [(f.episode, f.step, f.action, f.before, f.after,
                               f.reward, f.pain) for f in frames]
                    watched.append(dict(index=len(frames), action=int(action),
                                        prefix=sha256(repr(prefix).encode()).hexdigest(),
                                        scores=scores, pricing=list(branches)))
                if action != scores["local_action"]:
                    d = bridge.demand
                    interventions.append(dict(index=len(system.experience_tree.frames),
                        fit=len(fits), source=bridge._current_stage, dst=d.stage_signal,
                        utility=d.utility, confidence=d.confidence, weight=bridge._credit_weight(d),
                        gap=scores["local_cost_gap"], raw=scores["stage_bonus"],
                        pricing=branches[-1], threshold=d.threshold, column=d.factor_id))
            elif planner.stage_bonus_weight == .05 and arm in ("base", "split", "validated") and bridge.demand:
                if "stage_progress" in scores:
                    counts["progress_seen"] += 1
                    counts["progress_positive"] += int(scores["stage_progress"] > 0.)
                    counts["progress_eligible"] += int(scores["stage_progress_weight"] > 0.)
                    counts["progress_changed"] += int(scores["stage_progress_change"])
                counts["requested"] += 1
                if bridge._credit_weight(bridge.demand) > 0:
                    counts["credit"] += 1
                    if not calls:
                        counts["not_scored"] += 1
                    elif any(hit for hit, _ in calls):
                        counts["hit"] += 1
                        if branches:
                            pair = list(branches[-1]["branches"].values())
                            if len(pair) == 2 and all(b["applied"] > 0 for b in pair):
                                counts["both_paid"] += 1
                                counts["different_time"] += int(pair[0]["hit"] != pair[1]["hit"])
                    else:
                        counts["miss"] += 1
                        assert len(levels) == len(calls) == planner.horizon
                        start = margin(bridge, state.as_array()[None])[0]
                        first, end = levels[-1], calls[-1][1]
                        best = [float(end[first == a].max()) for a in np.unique(first)]
                        if max(best) > start and np.ptp(best) > 1e-8:
                            counts["miss_distinct_progress"] += 1
            return action

        stack.enter_context(patch.object(bridge, "stage_bonus", sample))
        stack.enter_context(patch.object(system.policy, "act", choose))
        if arm in ("base", "split", "validated"):
            stack.enter_context(patch.object(type(planner), "_prune_indices", layer))
        return system

    with ExitStack() as stack:
        stack.enter_context(patch.object(stage_bridge, "arrival_values", prices))
        stack.enter_context(patch.object(transfer, "build_search_system", create))
        result = transfer.collect((task, seed, "review"))
        system, = systems
        assert [x["index"] for x in interventions] == [x["index"] for x in result["switches"]]
        for record in interventions:
            record["observed"] = factual_suffix(system.experience_tree.frames, record["index"],
                                                system.policy.planner.horizon)
        if arm == "base":
            # Re-run the full beam at the higher weight after training is frozen.
            system.policy.planner.stage_bonus_weight = 1.
            result["unit_frozen"] = [system.evaluate(1, seed_base=4_000_000 + seed + i)["mean_net_return"]
                                     for i in range(12)]
        if arm in ("base", "split", "validated"):
            result["threshold"] = dict(counts)
        result.update(arm=arm, fits=fits, interventions=interventions, watched=watched)
    if arm == "validated":
        system.policy.planner.stage_bonus_weight = .05
        result["review"] = system.review_stage_progress_control(
            seed_base=5_000_000 + seed, pairs_per_window=3)
        result["progress"] = system.stage_bridge.progress.diagnostics()
        if result["review"]["approved"]:
            result["after_review"] = [system.evaluate(1, seed_base=4_000_000 + seed + i)["mean_net_return"]
                                      for i in range(12)]
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=tuple(transfer.FACTORIES),
                        default=["DelayedCartPole", "Flappy"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7301, 12101, 12301])
    arms = ["base", "safe", "first_hop", "flat", "unit"]
    parser.add_argument("--arms", nargs="+", choices=arms + ["split", "validated"], default=arms)
    parser.add_argument("--watch", nargs="+", type=int, default=[])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--out", default="stage_price_audit.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(collect, product(args.tasks, args.seeds, args.arms, [args.watch])))
    for task, arm in product(args.tasks, args.arms):
        selected = [r for r in rows if (r["task"], r["arm"]) == (task, arm)]
        print(task, arm, mean(v for r in selected for v in r["returns"]),
              [len(r["switches"]) for r in selected], sum(r["counts"].get("changes", 0) for r in selected))
    transfer.ROOT.mkdir(exist_ok=True, parents=True)
    (transfer.ROOT / args.out).write_text(
        json.dumps(rows, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
