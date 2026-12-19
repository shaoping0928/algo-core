"""Locate Flappy stage proposal losses on matched R6 training and frozen traces.

Run the default train, frozen, then report modes in order with the same seeds.
The local pickle caches are only for reusing this probe's own trained systems.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import pickle
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.types import Transition
from probes.joint_quality import ROOT, build, encode, training_state


OUT = ROOT / "joint_demand_diagnosis"
ROUNDS = 6


def reference(seed, arm):
    directory = ("joint_quality_connected_r6" if arm == "full" else
                 "joint_quality_extra_r6" if seed > 830000 else "joint_quality_r6")
    return json.loads((ROOT / directory / f"Flappy_{seed}_{arm}.json").read_text(encoding="utf8"))


def train(job):
    seed, arm = job
    start = perf_counter()
    system, _ = build("Flappy", seed, arm, ROUNDS)
    ref = reference(seed, arm)
    data, digest = [], sha256()
    for i in range(ROUNDS):
        system.begin_training_round()
        cfg = system.config
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = system.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                                tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        system.fit(data)
        state = dict(training_state(system), digest=digest.hexdigest())
        assert all(ref["train"][i][k] == v for k, v in state.items()
                   if k in ref["train"][i]), (seed, arm, i, state)
        path = OUT / f"{seed}_{arm}_r{i+1}.pkl"
        with path.open("wb") as stream:
            pickle.dump((system, rows, state), stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(seed, arm, i+1, digest.hexdigest()[:12], round(perf_counter()-start, 1), flush=True)


def snapshot(seed, arm, index):
    with (OUT / f"{seed}_{arm}_r{index}.pkl").open("rb") as stream:
        return pickle.load(stream)


def frozen(job):
    """Execute native and toggled policies on the same held-out world seeds."""
    seed, arm = job
    s, _, _ = snapshot(seed, arm, ROUNDS)
    s.config.max_episode_steps = 2000
    base = 9_300_000 + seed
    ref = reference(seed, arm)
    # No trial authority was approved on these models.
    assert not any(review["approved"] for review in ref["reviews"].values())
    locked = training_state(s)
    b = s.stage_bridge
    observe = b.observe_step
    act = s.policy.act
    output = {}
    for mode, guard in (("native", b.guard_stage_return), ("toggled", not b.guard_stage_return)):
        rows, counts, plans = [], Counter(), []
        digest = sha256()
        executed = None

        def choose(state, history):
            nonlocal executed
            executed = int(act(state, history=history))
            return executed

        def step(obs, after, signal, done):
            world = base if not rows else rows[-1].episode + int(rows[-1].signal.done)
            plan = s.policy.last_plan
            action = executed
            assert int(plan.first_action) == action
            c = plan.components
            rows.append(Transition(obs.copy(), action, after.copy(), signal, world, b._step_index))
            digest.update(repr((world, b._step_index, tuple(obs), action, tuple(after), signal)).encode())
            counts.update(plans=1, requests=int(b.demand is not None),
                          priced=int(b.demand_price() > 0), bonus=int(c["stage_bonus"] != 0),
                          changed=int(c["local_action"] != action))
            plans.append((b.demand.stage_signal if b.demand else None,
                          b.demand.factor_id if b.demand else None,
                          int(c["local_action"]), float(c["stage_bonus"])))
            return observe(obs, after, signal, done)

        with patch.object(b, "guard_stage_return", guard), patch.object(b, "observe_step", step), \
                patch.object(s.policy, "act", choose):
            result = s.evaluate(24, seed_base=base, details=True)
        assert training_state(s) == locked
        assert sum(result["world_steps"]) == len(rows)
        assert sum(r.signal.done for r in rows) == 24
        if mode == "native":
            assert result["world_steps"] == ref["evaluation"]["world_steps"]
            assert all(counts[k] == ref["evaluation"]["counts"][k]
                       for k in ("plans", "requests", "bonus", "changed"))
        output[mode] = dict(rows=rows, plans=plans, digest=digest.hexdigest(), guard=guard,
                            counts=counts, world_steps=result["world_steps"])
        print(seed, arm, mode, counts, digest.hexdigest()[:12], flush=True)
    with (OUT / f"{seed}_{arm}_frozen.pkl").open("wb") as stream:
        pickle.dump(output, stream, protocol=pickle.HIGHEST_PROTOCOL)


def trace_bridge(b, rows, *, guard, split=None, expected=None):
    """Run only the real bridge cursor on a fixed executed state/action stream.

    A plan is requested at entry, then spans multiple decision frames. Capture
    the native beam's positive proposals before confidence and return checks.
    No proposed action or unexecuted branch is treated as an observation.
    """
    calls, choices, frames = [], [], Counter()
    plan, path = b.plan_stage, b._path_demand
    candidates = []

    def propose(best):
        d = path(best)
        key = b.return_key(d)
        credit = b.passage_credit.get(key)
        belief = b.factor_evidence(d)
        reason = ("confidence" if d.confidence < b.min_stage_confidence else
                  "low_return" if b._low_return(d.stage_signal) else
                  "verified" if b._credit_weight(d) > 0 else "pending_credit")
        candidates.append(dict(target=d.stage_signal, factor=d.factor_id, threshold=d.threshold,
                               pre_exit=d.pre_exit, above=d.above, confidence=d.confidence,
                               source_rate=d.source_rate, path_value=best[2], utility=d.utility,
                               credit=asdict(credit) if credit else None,
                               factor_credit=asdict(belief) if belief else None,
                               weight=b._credit_weight(d), reason=reason))
        return d

    def choose(source, *, observation):
        candidates.clear()
        all_edges = b._entry_edges(source, None)
        unmet = b._entry_edges(source, observation)
        d = plan(source, observation=observation)
        if d is not None:
            reason = "verified" if b._credit_weight(d) > 0 else "pending_credit"
        elif not all_edges:
            reason = "no_entry"
        elif not unmet:
            reason = "already_met"
        elif not candidates:
            reason = "no_positive_path"
        else:
            reason = "low_return" if any(c["reason"] == "low_return" for c in candidates) else "confidence"
        calls.append(dict(episode=r.episode, step=b._step_index, source=source,
                          eligible=len(all_edges), unmet=len(unmet), candidates=candidates.copy(),
                          reason=reason, frames=0))
        return d

    # This independent shadow has no input into the active cut or demand.
    # The unmodified evaluation log checks that suppression preserves each
    # target/factor pair when replaying its native trajectory.
    with patch.object(b, "event_memory", None), b.evaluation(), patch.object(b, "guard_stage_return", guard), \
            patch.object(b, "split_credit", b.split_credit if split is None else split), \
            patch.object(b, "plan_stage", choose), patch.object(b, "_path_demand", propose):
        for i, r in enumerate(rows):
            if r.step == 0:
                b.begin_episode(r.obs)
            assert b._step_index == r.step
            d = b.demand
            choice = (d.stage_signal, d.factor_id) if d else (None, None)
            choices.append(choice)
            if expected is not None:
                assert choice == expected[i][:2], (i, choice, expected[i])
            current = calls[-1]
            current["frames"] += 1
            frames[current["reason"]] += 1
            hits = b.observe_step(r.obs, r.next_obs, r.signal, r.signal.done, action=r.action)
            if hits or r.signal.done:
                current["end"] = hits[0] if hits else "terminal"
    requests = sum(x[0] is not None for x in choices)
    assert requests == frames["verified"] + frames["pending_credit"]
    return dict(frames=frames, entries=Counter(c["reason"] for c in calls),
                requests=requests, events=[c for c in calls if c["frames"]]), choices


def arrival_curve(b, rows):
    """Reconstruct the episode votes and guard statistic from real crossing steps."""
    by_episode = defaultdict(list)
    for r in rows:
        by_episode[r.episode].append(r)
    episodes = b.memory.episode_ids
    observations = defaultdict(lambda: defaultdict(list))
    for p in b.memory.segments:
        ep = episodes[p.trajectory_index]
        if p.reached and by_episode[ep][-1].signal.done:
            observations[p.key_signal][ep].append(p.stop-1)
    results = {}
    for name, seen in observations.items():
        votes = []
        for ep, indices in sorted(seen.items()):
            items = by_episode[ep]
            values, future = np.zeros(len(items)), 0.
            for i in reversed(range(len(items))):
                sig = items[i].signal
                future = float(sig.dopamine - sig.pain) + b.stage_gamma*future
                values[i] = future
            vote = float((values[indices] - values.mean()).mean())
            votes.append(dict(episode=ep, steps=len(items), crossings=indices,
                              baseline=float(values.mean()), crossing=float(values[indices].mean()),
                              relative=vote))
        n, mean = b._arrival_stats[name]
        assert len(votes) == n and np.isclose(np.mean([v["relative"] for v in votes]), mean)
        results[name] = dict(episodes=n, relative=mean, blocked=b._low_return(name),
                             negative=sum(v["relative"] < 0 for v in votes), votes=votes)
    assert results.keys() == b._arrival_stats.keys()
    return results


def round_trace(seed, arm):
    data, rounds, previous = [], [], None
    ref = reference(seed, arm)
    for index in range(1, ROUNDS+1):
        s, rows, state = snapshot(seed, arm, index)
        assert state["digest"] == ref["train"][index-1]["digest"]
        b = s.stage_bridge
        frames = s.experience_tree.frames[-len(rows):]
        data.extend(rows)
        uses = [use for row in rows for use in
                (row.info.get("rule_feedback") or {}).get("selected", {}).values()]
        trace = dict(index=index, digest=state["digest"], active_world_rules=state["rules"],
                     active_expressions=[dict(target=m.target, expression=expr)
                                         for m in s.world.rule_bank.learners for expr in m.active()],
                     rule_uses=len(uses), rule_applied=sum(bool(u["applied"]) for u in uses),
                     schema=b.cut_schema(), admitted=sorted(b.admitted), regime=b._regime_pred,
                     partition=b.partition_memory.report, stage_rules=b.rule_memory.report,
                     passages=len(b.memory.segments), guard=b.guard_stage_return,
                     split=b.split_credit, min_confidence=b.min_stage_confidence,
                     min_support=b.min_support, gamma=b.stage_gamma,
                     returns=arrival_curve(b, data), training_requests=sum(f.demand is not None for f in frames),
                     training_cuts=Counter(f.cut for f in frames if f.cut),
                     settlements=b.settlements, fitted_demand=b.diagnostics()["demand"],
                     credit=[dict(key=k._asdict(), **asdict(v)) for k,v in b.passage_credit.items()],
                     edges=[asdict(e) for graph in (b._stage_edges, b._continuations)
                            for group in graph.values() for e in group])
        # Replay the actual collection against its PRECEDING refit. Credit is
        # frozen here, so verify requests against the original committed log.
        if previous is not None:
            replay, choices = trace_bridge(previous, rows, guard=previous.guard_stage_return)
            replay["differences_from_log"] = sum(
                choice != (f.demand, f.factor) for choice, f in zip(choices, frames))
            trace["collection_replay"] = replay
        # Always compare the exact same reset observation with guard on/off.
        for guard in (False, True):
            result, _ = trace_bridge(b, rows[:1], guard=guard)
            trace["reset_guard_" + ("on" if guard else "off")] = result["events"][0]
        rounds.append(trace)
        previous = b
    return rounds, s


def first_difference(left, right, *, action_only=False):
    for i, (x, y) in enumerate(zip(left, right)):
        assert (x.episode, x.step) == (y.episode, y.step)
        assert np.array_equal(x.before, y.before)
        if x.action != y.action or (not action_only and (x.demand, x.factor) != (y.demand, y.factor)):
            def detail(frame):
                return dict(action=frame.action, local=frame.local_action,
                            target=frame.demand, factor=frame.factor)
            return dict(index=i, episode=x.episode, step=x.step, observation=x.before,
                        recent=detail(x), full=detail(y))
        assert np.array_equal(x.after, y.after)
    return None


def paired_actions(left, right):
    """Only attribute an action disagreement before the trajectories fork."""
    grouped = []
    for run in (left, right):
        worlds = defaultdict(list)
        for row, plan in zip(run["rows"], run["plans"]):
            worlds[row.episode].append((row, plan))
        grouped.append(worlds)
    first, second = grouped
    assert first.keys() == second.keys()
    results = []
    for world, entries in first.items():
        other = second[world]
        item = dict(world=world, steps=[len(entries), len(other)], first_demand_difference=None,
                    first_action_difference=None)
        for (x, p), (y, q) in zip(entries, other):
            assert x.step == y.step and np.array_equal(x.obs, y.obs)
            if p[:2] != q[:2] and item["first_demand_difference"] is None:
                item["first_demand_difference"] = dict(step=x.step, left=p[:2], right=q[:2])
            if x.action != y.action:
                item["first_action_difference"] = dict(step=x.step, obs=x.obs.tolist(),
                    actions=[x.action, y.action], local=[p[2], q[2]], bonus=[p[3], q[3]],
                    left=p[:2], right=q[:2])
                break
            assert np.array_equal(x.next_obs, y.next_obs) and x.signal == y.signal
        else:
            assert len(entries) == len(other)
        results.append(item)
    return results


def write_report(name, obj):
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, default=encode, allow_nan=False), encoding="utf8")


def diagnose(seed):
    rounds, models, evaluations = {}, {}, {}
    for arm in ("recent", "full"):
        rounds[arm], models[arm] = round_trace(seed, arm)
        with (OUT / f"{seed}_{arm}_frozen.pkl").open("rb") as stream:
            evaluations[arm] = pickle.load(stream)
    logs = [s.experience_tree.frames for s in models.values()]
    diff = first_difference(*logs)
    report = dict(seed=seed, first_training_difference=diff, rounds=rounds, evaluation={}, fixed={},
                  first_training_action_difference=first_difference(*logs, action_only=True),
                  recent_vs_full=paired_actions(evaluations["recent"]["native"],
                                                evaluations["full"]["native"]))
    for owner, evaluations_by_mode in evaluations.items():
        native, toggled = evaluations_by_mode["native"], evaluations_by_mode["toggled"]
        obs = native["rows"]
        def strip(d):
            return {k:v for k,v in d.items() if k not in ("rows", "plans")}
        report["evaluation"][owner] = dict(native=strip(native), toggled=strip(toggled),
                                           paired=paired_actions(native, toggled),
                                           identical=native["digest"] == toggled["digest"])
        fixed = report["fixed"][owner] = {}
        for arm, s in models.items():
            b = s.stage_bridge
            for mode, guard in (("native", b.guard_stage_return), ("toggled", not b.guard_stage_return)):
                expected = native["plans"] if mode == "native" and owner == arm else None
                result, choices = trace_bridge(b, obs, guard=guard, expected=expected)
                fixed[f"{arm}_{mode}"] = result
                if owner == arm:
                    alternate, alt_choices = trace_bridge(b, obs, guard=guard, split=not b.split_credit)
                    result["toggle_split_credit"] = dict(
                        frames=alternate["frames"], requests=alternate["requests"],
                        changed=sum(a != c for a,c in zip(alt_choices, choices)))
    write_report(f"Flappy_{seed}.json", report)
    print(seed, diff, report["evaluation"]["full"]["toggled"]["counts"], flush=True)


def summarize(seeds):
    summary = []
    for seed in seeds:
        r = json.loads((OUT / f"Flappy_{seed}.json").read_text(encoding="utf8"))
        entry = dict(seed=seed, first_training_difference=r["first_training_difference"],
                     first_training_action_difference=r["first_training_action_difference"])
        for arm in ("recent", "full"):
            rounds = r["rounds"][arm]
            evaluation = r["evaluation"][arm]
            fixed = r["fixed"][arm]
            entry[arm] = dict(
                training_requests=[x["training_requests"] for x in rounds],
                collection_replay_mismatches=sum(
                    x["collection_replay"]["differences_from_log"] for x in rounds[1:]),
                active_world_rules=[x["active_world_rules"] for x in rounds],
                applied_world_rules=[x["rule_applied"] for x in rounds],
                regimes=[x["regime"] for x in rounds],
                admitted=[x["admitted"] for x in rounds],
                relative_return=[{k:v["relative"] for k,v in x["returns"].items()} for x in rounds],
                reset_guard_on=[x["reset_guard_on"]["reason"] for x in rounds],
                reset_guard_off=[x["reset_guard_off"]["reason"] for x in rounds],
                native=evaluation["native"]["counts"],
                toggled=evaluation["toggled"]["counts"],
                identical=evaluation["identical"],
                changed_worlds=sum(w["first_action_difference"] is not None
                                   for w in evaluation["paired"]),
                decisions_on_native={name:v["frames"] for name,v in fixed.items()},
                split_toggles={name:v["toggle_split_credit"] for name,v in fixed.items()
                               if "toggle_split_credit" in v})
        summary.append(entry)
    write_report("summary.json", summary)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int,
                   default=[18701, 21101, 22101, 848701, 851101, 852101])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--arms", nargs="+", choices=["recent", "full"], default=["recent", "full"])
    p.add_argument("--mode", choices=["train", "frozen", "report"], default="train")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.mode == "report":
            list(pool.map(diagnose, args.seeds))
            summarize(args.seeds)
            return
        run = train if args.mode == "train" else frozen
        list(pool.map(run, [(seed, arm) for seed in args.seeds for arm in args.arms]))


if __name__ == "__main__":
    main()
