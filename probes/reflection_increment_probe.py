"""Compare search routers on identical factual steps and frozen test episodes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from core.arch import SearchMonitorConfig
from core.arch.loop import _with_terminal_signal
from core.arch.search_monitor import ACTION, HEADS, OFF, STATE
from core.arch.search_reflection import SearchReflection, _FIELDS
from core.arch.transition_kernel import TransitionKernel
from probes.world_rule_probe import TASKS, train


class Rotation:
    """Equal-cost control with no information about the magnitude of errors."""
    def __init__(self):
        self.cursor = 0
        self.counts = Counter()

    def discover(self, learners):
        bank = list(learners.values())
        used = 0
        for i in range(len(bank)):
            j = (self.cursor + i) % len(bank)
            if bank[j].discovery_due():
                self.counts[bank[j].target] += 1
                bank[j]._discover()
                used += 1
                if used == 2:
                    self.cursor = (j + 1) % len(bank)
                    break

    def report(self):
        return {name: dict(selected=n) for name, n in self.counts.items()}


def replay_challengers(tree):
    # Independent banks, one chronological pass each. Read the frozen pre-action
    # nodes before exposing the executed action's gains to any of the learners.
    arms = dict(absolute=SearchReflection(TransitionKernel()),
                adaptive=SearchReflection(TransitionKernel(), incremental=True, budget=2),
                rotation=SearchReflection(TransitionKernel(), incremental=True))
    arms["rotation"].budget = Rotation()
    for frame in tree.frames:
        record = frame.search_feedback
        if not record:
            continue
        heads = tuple(tuple(float(record[name][k]) for k in _FIELDS) for name in HEADS)
        context = tuple(record["reflection"]["context"])
        for learner in arms.values():
            proposal = learner.propose(heads, context)
            learner.open_trial(heads, proposal)
            learner.observe((frame.episode, frame.step), dict(record, reflection=vars(proposal)))
    return arms


def episode_metrics(samples):
    """The permutation expectation conditions on this episode's exact mode counts."""
    s, d, modes, forecast = np.asarray(samples, dtype=float).T
    selected = (modes != OFF) * s + (modes == ACTION) * d
    shuffled = (modes != OFF).mean() * s.mean() + (modes == ACTION).mean() * d.mean()
    return dict(steps=len(samples), action_steps=int(sum(modes == ACTION)),
                state_steps=int(sum(modes == STATE)), gain=float(selected.mean()),
                varying=int(np.ptp(modes) > 0), conditional_gain=float(selected.mean() - shuffled),
                delta_mse=float(np.mean((forecast - d)**2)),
                delta_vs_frozen=float(np.mean((forecast.mean() - d)**2 - (forecast - d)**2)))


def frozen_test(system, arms, seed_base, worlds, *, audit=None):
    episodes, examples = [], {}
    factory = system.env_factory

    def instrument(seed):
        env = factory(seed)
        step = env.step
        samples = defaultdict(lambda: defaultdict(list))
        episodes.append(samples)

        def observe(action):
            view = system.policy.last_plan.search_observation
            heads = tuple(tuple(float(getattr(h, k)) for k in _FIELDS) for h in view.heads)
            proposals = {arm: model.propose(heads, view.proposal.context) for arm, model in arms.items()}
            proposals["incremental"] = view.proposal
            obs, signal, done = step(action)
            label, _ = _with_terminal_signal(signal, done)
            fact = view.feedback(action, label, planned=True, controlled=False)
            if audit is not None:
                audit(seed, heads, view.proposal, fact)
            for i, name in enumerate(HEADS):
                s, d = fact[name]["state_improvement"], fact[name]["action_improvement"]
                prior, delta = view.proposal.baselines[i]
                modes = (0., prior, prior + delta)
                samples["mean"][name].append((s, d, int(np.argmax(modes)), delta))
                for arm, p in proposals.items():
                    q = p.estimates[i][1] if p.estimates else p.gains[i][1] - p.gains[i][0]
                    mode = p.modes[i]
                    samples[arm][name].append((s, d, mode, q))
                    key = f"{arm}.{name}.{mode}"
                    if mode and key not in examples:
                        examples[key] = dict(seed=seed, step=len(samples[arm][name])-1,
                                             action=int(action), inputs=heads[i] + p.context,
                                             expressions=p.expressions[i] if p.expressions else None,
                                             scores=p.gains[i], delta_prediction=q, actual_delta=d,
                                             actual_state_gain=s)
            return obs, signal, done

        env.step = observe
        return env

    with patch.object(system, "env_factory", instrument):
        result = system.evaluate(worlds, seed_base, details=True)
    metrics = {}
    for arm in episodes[0]:
        metrics[arm] = {}
        for name in HEADS:
            rows = [episode_metrics(e[arm][name]) for e in episodes]
            metrics[arm][name] = {key: (sum if key in ("varying", "steps", "state_steps", "action_steps")
                                        else mean)(r[key] for r in rows) for key in rows[0]}
    return metrics, examples, result["world_net_returns"]


def approved_diagnostics(system, seed_base, worlds, baseline):
    """Test a fixed routing choice in an isolated copy, without granting credit."""
    model = deepcopy(system)
    router = model.planner.search_monitor.reflection
    factory = model.env_factory
    policy = model.policy
    act = policy.act
    trajectories = []

    def instrument(seed):
        trajectories.append([])
        return factory(seed)

    def trace(state, history=None):
        action = act(state, history=history)
        plan = policy.last_plan
        p = plan.search_observation.proposal
        trajectories[-1].append(dict(action=int(action), modes=p.modes,
                                     controlled=bool(plan.components["monitor_controlled"]),
                                     tied=plan.components["monitor_tied_actions"],
                                     scores=p.gains, expressions=p.expressions))
        return action

    def collect():
        trajectories.clear()
        with patch.object(model, "env_factory", instrument), patch.object(policy, "act", trace):
            values = model.evaluate(worlds, seed_base, details=True)["world_net_returns"]
        return values, list(trajectories)

    values, active = collect()
    used = Counter(p["modes"] for episode in active for p in episode if p["controlled"])
    fixed = {}
    preview = router.preview
    for modes in used:
        with patch.object(router, "preview", lambda x: replace(preview(x), modes=modes)):
            fixed[str(modes)] = collect()[0]
    router.approved_version = None
    original, reference = collect()
    if original != baseline:
        raise AssertionError("baseline changed during frozen diagnostics")
    forks = []
    for i, (a, b) in enumerate(zip(reference, active)):
        for j, (left, right) in enumerate(zip(a, b)):
            if left["action"] != right["action"]:
                forks.append(dict(seed=seed_base+i, step=j, original=left["action"], selected=right))
                break
    return dict(usage={str(k): v for k, v in used.items()}, fixed=fixed, forks=forks, returns=values)


def run(job):
    task, seed, worlds = job
    system, _, _ = train(task, seed, True, search_monitor=SearchMonitorConfig(
        reflection=True, reflection_incremental=True))
    primary = system.planner.search_monitor.reflection
    arms = replay_challengers(system.experience_tree)
    models = dict(arms, incremental=primary)
    before = {k: model.report() for k, model in models.items()}
    if any(r["settled"] != primary.settled for r in before.values()):
        raise AssertionError("missing shadow labels")
    base = 60_000_000 + 10000 * seed
    scores, examples, baseline = frozen_test(system, arms, base, worlds)
    if before != {k: model.report() for k, model in models.items()}:
        raise AssertionError("test supplied training credit")
    # Only the preselected full incremental policy is eligible for review.
    review = system.review_search_control(seed_base=base + worlds)
    deployed = system.evaluate(worlds, base, details=True)["world_net_returns"]
    if not review["approved"] and baseline != deployed:
        raise AssertionError("unapproved intervention")
    diagnostics = approved_diagnostics(system, base, worlds, baseline) if review["approved"] else None
    if diagnostics and diagnostics["returns"] != deployed:
        raise AssertionError("deployed policy changed during frozen diagnostics")
    return dict(task=task.__name__, seed=seed, test_base=base, metrics=scores, examples=examples,
                routers=before, review=review, baseline=baseline, deployed=deployed,
                approved_diagnostics=diagnostics)


def summarize(rows):
    result = dict(reviewed=sum(bool(r["review"]["ledger"]) for r in rows),
                  approved=sum(r["review"]["approved"] for r in rows),
                  baseline=mean(mean(r["baseline"]) for r in rows),
                  deployed=mean(mean(r["deployed"]) for r in rows))
    for head in HEADS:
        result[head] = {}
        for arm in rows[0]["metrics"]:
            values = [r["metrics"][arm][head] for r in rows]
            result[head][arm] = {k: (sum if k in ("varying", "steps", "state_steps", "action_steps")
                                     else mean)(row[k] for row in values) for k in values[0]}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1801, 1901, 10)))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (not 1 <= args.worlds <= 9968 or args.jobs < 1 or min(args.seeds) < 0
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("expected positive budgets and distinct nonnegative training seeds")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds])))
    summary = {t.__name__: summarize([r for r in rows if r["task"] == t.__name__]) for t in TASKS}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2, allow_nan=False),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
