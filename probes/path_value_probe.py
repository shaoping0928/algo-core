"""Compare identical frozen models, then measure the effect on data collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from probes.world_rule_probe import TASKS, train


def evaluate(system, worlds, seed_base, *, tie=False, reserve=0, path=False, reverse=False):
    planner = system.planner
    policy = system.policy
    saved = (planner.path_tie_break, planner.beam_tie_reserve, planner.value_aggregation,
             planner.score_policy.value_aggregation, policy.action_space, planner.selected_path_sink)
    chosen = []
    try:
        planner.path_tie_break = tie
        planner.beam_tie_reserve = reserve
        planner.value_aggregation = planner.score_policy.value_aggregation = "path" if path else "blend"
        if reverse:
            policy.action_space = policy.action_space[::-1]
        planner.selected_path_sink = lambda sequence: chosen.append(sequence[0][0])
        scores = system.evaluate(worlds=worlds, seed_base=seed_base, details=True)
    finally:
        (planner.path_tie_break, planner.beam_tie_reserve, planner.value_aggregation,
         planner.score_policy.value_aggregation, policy.action_space, planner.selected_path_sink) = saved
    return dict(net=scores["mean_net_return"], success=round(worlds * scores["success_rate"]),
                pain=round(worlds * scores["pain_rate"]), returns=scores["world_net_returns"],
                decisions=len(chosen), actions_sha256=sha256(np.asarray(chosen, dtype="<i8").tobytes()).hexdigest())


def crossed(system, other, worlds, base):
    """Keep the state/value pipeline, replacing only the planner's frozen world."""
    original = system.policy.world
    try:
        system.policy.world = other.world
        return evaluate(system, worlds, base, tie=True)
    finally:
        system.policy.world = original


def run(job):
    task, seed, worlds = job
    base = 1_000_000 + seed * 10_000
    system, rounds, _ = train(task, seed, True, fit_signals=True)
    learners = system.world.rule_bank.learners
    before = [(r.clock, r.feedback_count, r.active()) for r in learners]
    reserve = len(system.policy.action_space)
    options = {
        "baseline": {}, "reversed": dict(reverse=True),
        "reserve": dict(reserve=reserve), "path": dict(path=True),
        "tie": dict(tie=True), "tie_reversed": dict(tie=True, reverse=True),
        "tie_reserve": dict(tie=True, reserve=reserve),
    }
    arms = {name: evaluate(system, worlds, base, **kw) for name, kw in options.items()}
    # Keep the canonical fallback and discounted final V, remove just the
    # learned immediate reward and terminal signal from the secondary key.
    weights = system.world.signal_weights
    try:
        system.world.signal_weights = np.zeros_like(weights)
        arms["tie_without_signals"] = evaluate(system, worlds, base, tie=True)
    finally:
        system.world.signal_weights = weights
    if before != [(r.clock, r.feedback_count, r.active()) for r in learners]:
        raise RuntimeError("frozen evaluation changed rule evidence")
    # A different policy can change which facts are observed and fitted.
    trained, other_rounds, _ = train(task, seed, True, path_tie_break=True)
    arms["retrained_tie"] = evaluate(trained, worlds, base, tie=True)
    arms["retrained_off"] = evaluate(trained, worlds, base)
    arms["retrained_world_only"] = crossed(system, trained, worlds, base)
    arms["retrained_value_side_only"] = crossed(trained, system, worlds, base)
    # Check value capacity with a matched pair of fresh training runs.
    for tie in (False, True):
        wider = train(task, seed, True, value_trees=32, path_tie_break=tie, fit_signals=True)[0]
        arms["wide_retrained_tie" if tie else "wide"] = evaluate(wider, worlds, base, tie=tie)
        if not tie:
            arms["wide_frozen_tie"] = evaluate(wider, worlds, base, tie=True)
    return dict(task=task.__name__, seed=seed, seed_base=base, arms=arms,
                baseline_rules=rounds[-1]["active"], retrained_rules=other_rounds[-1]["active"])


def summarize(rows):
    report = {}
    for name in rows[0]["arms"]:
        data = [r["arms"][name] for r in rows]
        delta = np.array([d["net"] - r["arms"]["baseline"]["net"] for d, r in zip(data, rows)])
        resampled = np.random.default_rng(17).choice(delta, (10000, len(delta))).mean(axis=1)
        report[name] = dict(mean=float(np.mean([d["net"] for d in data])),
                            success=sum(d["success"] for d in data), pain=sum(d["pain"] for d in data),
                            seed_wins=int((delta > 1e-9).sum()), seed_losses=int((delta < -1e-9).sum()),
                            gain_interval=np.quantile(resampled, [.025, .975]).tolist())
    report["tie_order_mismatches"] = sum(
        a != b for r in rows for a, b in zip(r["arms"]["tie"]["returns"],
                                            r["arms"]["tie_reversed"]["returns"]))
    report["tie_order_action_mismatches_by_seed"] = sum(
        r["arms"]["tie"]["actions_sha256"] != r["arms"]["tie_reversed"]["actions_sha256"]
        for r in rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(401, 501, 10)))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.worlds, args.jobs) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive world/job counts and unique seeds required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, product(TASKS, args.seeds, [args.worlds])))
    summary = {task.__name__: summarize([r for r in rows if r["task"] == task.__name__])
               for task in TASKS}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(dict(worlds=args.worlds, summary=summary, rows=rows),
                                       indent=2, allow_nan=False), encoding="utf8")
