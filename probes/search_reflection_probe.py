"""Frozen search review on distinct worlds, followed by paired read-only testing."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from core.arch import SearchMonitorConfig
from probes.world_rule_probe import TASKS, train


def route(modes):
    return "/".join(("off", "state", "action")[mode] for mode in modes)


def run(job):
    task, seed, pairs, worlds = job
    system, _, _ = train(task, seed, True, search_monitor=SearchMonitorConfig(reflection=True))
    monitor = system.planner.search_monitor
    reflection = monitor.reflection
    before = reflection.report()
    original_gain = {name: monitor.kernel.stats("search." + name).mean_gain
                     for name in before["forecast_gain"]}
    counts, witnesses = Counter(), {}
    for frame in system.experience_tree.frames:
        record = frame.search_feedback
        if not record:
            continue
        proposal = record["reflection"]
        key = route(proposal["modes"])
        counts[key] += 1
        if key not in witnesses:
            witnesses[key] = dict(episode=frame.episode, step=frame.step, action=frame.action,
                                  proposal=proposal, reward=record["reward"], done=record["done"])
    base = 20_000_000 + 10000 * seed
    # Log the first actual use of each routing choice during validation.
    # Just having a formula in the library does not imply it won any votes.
    policy = system.policy
    act = type(policy).act
    used, examples = Counter(), {}

    def trace(frozen, state, history=None):
        action = act(frozen, state, history=history)
        plan = frozen.last_plan
        if plan.components.get("monitor_controlled"):
            view = plan.search_observation
            key = route(view.modes)
            used[key] += 1
            if key not in examples:
                examples[key] = dict(action=int(action), state=state.as_array().tolist(),
                                     heads=[head.inputs() for head in view.heads],
                                     proposal=vars(view.proposal), tied=plan.components["monitor_tied_actions"])
        return action

    with patch.object(type(policy), "act", trace):
        check = system.review_search_control(seed_base=base, pairs_per_window=pairs)
    if sum(used.values()) != sum(w["intervention_steps"] for w in check["windows"]):
        raise AssertionError("review lost an executed routing decision")
    # The holdout is never used for approval. Disable permission on an
    # independent frozen copy for paired testing of the deployed policy.
    baseline = deepcopy(system)
    baseline.planner.search_monitor.reflection.approved_version = None
    test_base = base + 4 * pairs

    def evaluate(model):
        return model.evaluate(worlds, test_base, details=True)["world_net_returns"]

    original, deployed = evaluate(baseline), evaluate(system)
    if not check["approved"] and original != deployed:
        raise AssertionError("rejected proposal changed control")
    after = reflection.report()
    if any(before[k] != after[k] for k in before if k != "approved_version"):
        raise AssertionError("validation or evaluation trained the router")
    return dict(task=task.__name__, seed=seed, forecast=before, proposals=counts, legacy_gain=original_gain,
                review_routes=used, review_examples=examples,
                witnesses=witnesses, review=check, test_base=test_base,
                baseline=original, deployed=deployed)


def summarize(rows):
    reviewed = [r for r in rows if r["review"]["windows"]]
    return dict(seeds=len(rows), reviewed=len(reviewed),
                approved=sum(r["review"]["approved"] for r in rows),
                forecast_gain={k: mean(r["forecast"]["forecast_gain"][k] for r in rows)
                               for k in ("reward", "done")},
                legacy_gain={k: mean(r["legacy_gain"][k] for r in rows) for k in ("reward", "done")},
                review_gain=mean(w["mean_gain"] for r in reviewed
                                 for w in r["review"]["windows"]) if reviewed else None,
                baseline=mean(mean(r["baseline"]) for r in rows),
                deployed=mean(mean(r["deployed"]) for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1701, 1801, 10)))
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.pairs < 2 or min(args.worlds, args.jobs) < 1 or min(args.seeds) < 0
            or 4 * args.pairs + args.worlds > 10000 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("expected unique seeds, positive budgets and disjoint validation and test worlds")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.pairs], [args.worlds])))
    summary = {task.__name__: summarize([r for r in rows if r["task"] == task.__name__])
               for task in TASKS}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2, allow_nan=False),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
