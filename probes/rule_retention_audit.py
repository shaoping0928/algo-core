"""Follow real rule promotions across refits and frozen, paired forecasts.

Run with python -m probes.rule_retention_audit. Only executed actions during
training settle trials. Neither forecast replay nor control evaluation trains.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from math import fsum, hypot
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.types import advance_action_history
from core.arch.world_rules import _numeric
from probes.architecture_oscillation_50r import _cartpole_lag2_factory, _flappy_factory
from probes.world_rule_probe import TASKS


FACTORIES = {task.__name__: task for task in TASKS}
FACTORIES["DelayedCartPole"] = _cartpole_lag2_factory
FACTORIES["Flappy"] = _flappy_factory
HORIZONS = (1, 4, 12)


def baseline_arithmetic(term, operand=False):
    """Count arithmetic on the forecast, excluding plain select fallbacks."""
    if not isinstance(term, tuple):
        return operand and term == "baseline"
    op, *args = term
    numeric = op in ("add", "sub", "mul") or (op == "copy" and operand)
    return any(baseline_arithmetic(arg, numeric) for arg in args)


def replay_windows(system, base, worlds):
    """Use identical starts for all horizons, after two real actions, within episodes."""
    states, histories, actions, targets = [], [], [], []
    horizon = max(HORIZONS)
    with system.evaluation_mode():
        for seed in range(base, base + worlds):
            rng = Random(seed)
            env = system.env_factory(seed)
            system.encoder.reset()
            system.memory.reset()
            obs = env.reset()
            system.memory.update(obs)
            history = np.empty(0)
            steps = []
            for _ in range(system.config.max_episode_steps):
                state = system.state(obs, history, annotate_inputs=False)
                action = rng.choice(env.action_space)
                obs, signal, done = env.step(action)
                if done:
                    break
                steps.append((state.as_array().copy(), history, action, np.asarray(obs).copy()))
                system.memory.update(obs, signal)
                history = advance_action_history(history, action, system.config.max_history)
            for t in range(system.config.max_history, len(steps) - horizon + 1):
                states.append(steps[t][0])
                histories.append(steps[t][1])
                actions.append([row[2] for row in steps[t:t+horizon]])
                targets.append([row[3] for row in steps[t:t+horizon]])
    if not states:
        raise ValueError("no complete nonterminal replay windows")
    return tuple(map(np.asarray, (states, histories, actions, targets)))


def forecast(system, replay):
    states, histories, actions, targets = replay
    errors = {}
    for enabled in (False, True):
        state, hist = states.copy(), histories.copy()
        for h, a in enumerate(actions.T, 1):
            state = system.world.predict_batch(state, a, hist, rules_ready=enabled)
            hist = np.column_stack((a, hist[:, :-1]))
            if h in HORIZONS:
                errors[enabled, h] = (state[:, :targets.shape[-1]] - targets[:, h-1])**2
    return {h: dict(off=float(errors[False, h].mean()), on=float(errors[True, h].mean()),
                    gain_by_coord=(errors[False, h] - errors[True, h]).mean(axis=0).tolist())
            for h in HORIZONS}


def validation(learner, rule, series, margins):
    """Inspect both completed blocks, including losing trials before recycling."""
    n = learner.window
    increments, gains = zip(*series)
    assert len(gains) == 2*n
    blocks = [fsum(values[i:i+n]) / n for values in (gains, increments) for i in (0, n)]
    delta = fsum(increments) / len(increments)
    se = hypot(*(d - delta for d in increments)) / len(increments)
    balance = sum((g > 0) - (g < 0) for g in gains)
    k = learner.library.min_confirmations
    supported = all(min(sum(s[:n]), sum(s[n:])) > 0 and sum(x > 0 for x in s) >= k
                    for s in margins)
    origin = rule.metadata.get("specialization")
    checks = dict(windows=min(blocks) > 0, confirmations=balance >= k,
                  background=origin is None or origin["revision"] == learner.specialization.revision,
                  margin=delta > 3*se, branches=supported)
    return dict(coord=learner.target, rule=rule.rule_id, version=rule.version,
                expression=rule.metadata["expression"], specialization=origin,
                born=rule.metadata["born"], result=rule.status, vs_base=blocks[:2],
                vs_incumbent=blocks[2:], hits_minus_misses=balance, se=se,
                failed=[key for key, passed in checks.items() if not passed])


def followup(completed, promotions, observed, versions, bank):
    """Rescore historical expressions on subsequent facts without issuing credit.

    The background is the original prediction on the executed action. No
    candidate under review can change a historical action or observation.
    """
    columns, background, targets = (np.asarray(values) for values in zip(*observed))
    promoted = {(e["coord"], e["rule"], e["version"]): e for e in promotions}
    for entry in completed:
        i = entry["coord"]
        n = bank.learners[i].window
        start = entry["born"]
        stop = start + 2*n
        entry["validation_versions"] = sorted(set(versions[start:stop]))
        end = min(stop + 2*n, len(observed))
        matched = promoted.get((i, entry["rule"], entry["version"]))
        entry["baseline_arithmetic"] = baseline_arithmetic(entry["term"])
        if matched is not None:
            matched["baseline_arithmetic"] = entry["baseline_arithmetic"]
        retired = matched and matched.get("retired")
        if retired:
            end = min(retired + 2*n, len(observed))
        y, b = targets[start:end, i], background[start:end, i]
        candidate = _numeric(entry.pop("term"), tuple(columns[start:end].T), b)
        gain = (b - y)**2 - (candidate - y)**2
        np.testing.assert_allclose(gain[:2*n].reshape(2, n).mean(axis=1),
                                   entry["vs_base"], atol=1e-14, rtol=1e-9)

        def block(t, size):
            values = gain[t-start:t-start+size]
            return dict(count=len(values), nonzero=int((values != 0).sum()),
                        wins=int((values > 0).sum()), losses=int((values < 0).sum()),
                        mean=float(values.mean()) if len(values) else None,
                        versions=sorted(set(versions[t:t+size])))

        entry["validation"] = block(start, 2*n)
        entry["next"] = block(stop, 2*n)
        if retired:
            matched["final_window"] = block(retired-n, n)
            matched["after_retirement"] = block(retired, 2*n)


def training_trace(system, rounds, worlds, base):
    """Observe the production bank at settlement without changing its decisions."""
    bank = system.world.rule_bank
    settle = bank.settle
    live, records, training, facts, versions = {}, [], [], [], []
    uses, snapshots, completed, trace = [], [], [], []

    def observe(observed):
        trace.append((tuple(bank.learners[0].pending[0].values()), bank.baseline.copy(), observed.copy()))
        issued = {}
        # The last settlement appends to these deques and removes them from
        # the library. Keep references only for that call. No extra trials.
        finishing = []
        for i, r in enumerate(bank.learners):
            for rule, *_ in r.pending[5]:
                if rule.rule_id == r.pending[4] and rule.status == "active":
                    issued[i] = (i, rule.rule_id, rule.version)
                series = r.increment.get(rule.rule_id)
                if series is not None and len(series) == 2*r.window-1:
                    finishing.append((r.expressions[rule.rule_id], r, rule, series,
                                      r.branch_gains.get(rule.rule_id, ())))
        feedback = settle(observed)
        completed.extend(dict(term=term, **validation(*args)) for term, *args in finishing)
        tick = bank.learners[0].clock
        for i, selection in feedback["selected"].items():
            entry = live[issued[i]]
            entry["chosen"] += 1
            entry["gain_sum"] += selection["gain"]
            if "first_use" not in entry:
                entry["first_use"] = dict(tick=tick, observed=float(observed[i]), **selection)
            if version > entry["promotion_version"]:
                entry["after_refit"] += 1
                entry["gain_after_refit"] += selection["gain"]
        uses.append(len(feedback["selected"]))
        active = {(i, rule.rule_id, rule.version): rule for i, learner in enumerate(bank.learners)
                  for rule in learner.library.macro_rules() if rule.status == "active"}
        for key in live.keys() - active.keys():
            live.pop(key)["retired"] = tick
        for key in sorted(active.keys() - live.keys()):
            i, rid, _ = key
            rule = active[key]
            entry = dict(coord=i, rule=rid, version=rule.version, expression=rule.metadata["expression"],
                         children=[(s.rule_id, s.version) for s in rule.steps
                                   if s.rule_id.startswith("learned_")],
                         promoted=tick, promotion_version=version, chosen=0, gain_sum=0.,
                         after_refit=0, gain_after_refit=0.)
            live[key] = entry
            records.append(entry)
        return feedback

    for version in range(rounds):
        system.begin_training_round()
        with patch.object(bank, "settle", observe):
            rows = system.collect_round()
        training.extend(rows)
        accepted = [row for row in rows if "rule_feedback" in row.info]
        facts.extend(accepted)
        versions.extend([version] * len(accepted))
        if len(facts) != len(uses) or any(r.clock != len(facts) for r in bank.learners):
            raise AssertionError("feedback and trial clocks diverged")
        snapshots.append(dict(version=version, steps=len(rows), settled=len(accepted),
                              proposed_total=sum(r.serial for r in bank.learners), live=len(live)))
        if version == rounds-1:
            replay = replay_windows(system, base, worlds)
            before = forecast(system, replay)
        system.fit(training)
    after = forecast(system, replay)
    for entry in records:
        stop = entry["promoted"]
        start = stop - 2 * bank.learners[entry["coord"]].window
        entry["validation_versions"] = sorted(set(versions[start:stop]))
        entry["validation_episodes"] = len({row.episode for row in facts[start:stop]})
        if "first_use" in entry:
            use = entry["first_use"]
            row = facts[use["tick"]-1]
            use.update(episode=int(row.episode), step=int(row.step), action=int(row.action),
                       obs=row.obs.tolist())
            if row.next_obs[entry["coord"]] != use["observed"]:
                raise AssertionError("misaligned factual trace")
    for i, learner in enumerate(bank.learners):
        winner = next(learner.ranked_expressions(), None)
        for (coord, rid, _), entry in live.items():
            if coord == i and learner.expressions[rid] == winner:
                entry["before_fit_gain"] = before[1]["gain_by_coord"][i]
                entry["after_fit_gain"] = after[1]["gain_by_coord"][i]
                break
    pending = sum(rule.status == "candidate" for r in bank.learners for rule in r.library.macro_rules())
    if len(completed) + pending != snapshots[-1]["proposed_total"]:
        raise AssertionError("lost a trial")
    if trace:
        followup(completed, records, trace, versions, bank)
    return dict(rounds=snapshots, promotions=records, pending=pending, validations=completed, settled=len(facts),
                chosen_steps=sum(n > 0 for n in uses), chosen_coordinates=sum(uses),
                windows=len(replay[0]), before=before, after=after)


def make_system(name, seed, rounds, steps, *, review=False, affine=False, specialize=False,
                share=False, properties=False):
    factory = FACTORIES[name]
    dim = factory(seed).obs_dim
    config = SystemConfig(steps_per_round=steps, rounds=rounds, max_episode_steps=60, horizon=3,
                          epsilon=.4, max_history=2, seed=seed, experience_tree=True)
    return build_search_system(factory, config, memory=WindowMemory(dim, 2),
                                 node_circuit_gpu=False, n_trees=4, min_leaf=2, step_stride=1,
                                 beam_width=6, ensemble_rounds=1, residual_rules=True,
                                 world_rule_review=review, world_rule_affine=affine,
                               world_rule_specialization=specialize, world_rule_sharing=share,
                               world_rule_properties=properties)


def run(job):
    name, seed, worlds, rounds, steps, affine = job
    factory = FACTORIES[name]
    system = make_system(name, seed, rounds, steps, affine=affine)
    base = 100_000_000 + seed * 1000
    trace = training_trace(system, rounds, worlds, base)
    bank = system.world.rule_bank

    def evidence():
        return [(r.clock, r.feedback_count, r.active()) for r in bank.learners]

    def returns():
        actions = []
        act = system.policy.act

        def start(seed):
            actions.append([])
            return factory(seed)

        def record(*args, **kwargs):
            action = act(*args, **kwargs)
            actions[-1].append(int(action))
            return action

        with patch.object(system, "env_factory", start), patch.object(system.policy, "act", record):
            metrics = system.evaluate(worlds=worlds, seed_base=base+worlds, details=True)
        return metrics["world_net_returns"], actions

    initial = evidence()
    with patch.object(system.world, "rule_bank", None):
        off, actions_off = returns()
    on, actions_on = returns()
    if evidence() != initial:
        raise AssertionError("evaluation changed rule evidence")
    first = [next((t for t, (x, y) in enumerate(zip(a, b), 1) if x != y), None)
             for a, b in zip(actions_off, actions_on, strict=True)]
    assert len(first) == worlds
    return dict(task=name, seed=seed, base=base, affine=affine,
                net_off=off, net_on=on, first_divergence=first, **trace)


def summarize(rows):
    records = [entry for r in rows for entry in r["promotions"]]
    winners = [e for e in records if "after_fit_gain" in e]
    trials = [e for r in rows for e in r["validations"]]
    eligible = [e for e in trials if e["next"]["count"] == 64
                and len(set(e["validation_versions"] + e["next"]["versions"])) == 1]
    same_fit = [e for e in eligible if e["result"] != "active"]
    promoted = [e for e in eligible if e["result"] == "active"]

    def later(group):
        gains = [e["next"]["mean"] for e in group]
        return dict(n=len(group), positive=sum(g > 1e-12 for g in gains),
                    negative=sum(g < -1e-12 for g in gains), neutral=sum(abs(g) <= 1e-12 for g in gains))

    delta = np.array([np.subtract(r["net_on"], r["net_off"]) for r in rows])
    count = sum(r["windows"] for r in rows)
    mse = {h: {arm: sum(r["windows"] * r["after"][h][arm] for r in rows) / count
               for arm in ("off", "on")} for h in HORIZONS}
    return dict(proposed=sum(r["rounds"][-1]["proposed_total"] for r in rows),
                pending=sum(r["pending"] for r in rows), promoted=len(records),
                baseline_arithmetic_promoted=sum(e["baseline_arithmetic"] for e in records),
                baseline_arithmetic_winners=sum(e["baseline_arithmetic"] for e in winners),
                promoted_same_fit=later(promoted),
                baseline_arithmetic_same_fit=later([e for e in promoted if e["baseline_arithmetic"]]),
                rejected_same_fit=later(same_fit),
                rejected_positive_windows=later([e for e in same_fit if "windows" not in e["failed"]]),
                passed_both_windows=sum("windows" not in t["failed"] for t in trials),
                passed_all=sum(not t["failed"] for t in trials),
                composed=sum(bool(e["children"]) for e in records),
                across_refits=sum(len(e["validation_versions"]) > 1 for e in records),
                chosen=sum(e["chosen"] > 0 for e in records),
                retired=sum("retired" in e for e in records),
                live=sum("retired" not in e for e in records), winners=len(winners),
                improved=sum(e["after_fit_gain"] > 1e-12 for e in winners),
                degraded=sum(e["after_fit_gain"] < -1e-12 for e in winners),
                flipped_bad=sum(e["before_fit_gain"] > 1e-12 and e["after_fit_gain"] < -1e-12
                                for e in winners),
                settled=sum(r["settled"] for r in rows),
                chosen_steps=sum(r["chosen_steps"] for r in rows), windows=count, mse=mse,
                changed_episodes=sum(t is not None for r in rows for t in r["first_divergence"]),
                return_delta=float(delta.mean()), per_seed_delta=delta.mean(axis=1).tolist(),
                wins=int((delta > 1e-9).sum()), losses=int((delta < -1e-9).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[3101, 3301, 3501, 3701, 3901])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--affine", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    jobs = [(name, seed, args.worlds, args.rounds, args.steps, args.affine)
            for name, seed in product(args.tasks, args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    summary = {name: summarize([r for r in rows if r["task"] == name]) for name in args.tasks}
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False),
                            encoding="utf-8")
