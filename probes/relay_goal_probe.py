"""Competing retrospective pointer joins. No destination label at forecast time.

python -m probes.relay_goal_probe --workers 6
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from core.arch import FeaturePoint, PointerSearchConfig, ReferenceRuleController, RelayControlConfig
from probes.feature_relay_probe import describe


def example(rng, permutation, position, scenario, frozen):
    def point(a, b):
        x, y, z = rng.sample(range(1_000_000), 3)
        v = (x + a, x, y + b, y, z, z + rng.randrange(1, 50_000))
        return FeaturePoint(tuple(v[j] for j in permutation))

    def unrelated():
        return point(*rng.sample(range(1, 1_000_000), 2))

    q, answer, u, v, w, z = rng.sample(range(1 << 50), 6)
    a, b = rng.sample(range(1, 1_000_000), 2)
    d = rng.randrange(1, 1000 if scenario == "near" else 500_000)
    source, target = point(a, b), point(a + d, b - d)
    other = point(a + 1, b + 2) if scenario == "trap" else unrelated()
    options = [(other, u if frozen else answer), (unrelated(), v if frozen else answer)]
    options.insert(position, (target, answer))
    return q, answer, [(q, source), *options, (unrelated(), w), (unrelated(), z)]


def controller(mode, budget):
    order = {"rotate": "round_robin", "fixed": "initial"}.get(mode, "progress")
    settings = RelayControlConfig(probe_terms=8, goal_limit=1 if mode == "first" else 3,
                                  goal_order=order)
    return ReferenceRuleController(max_rules=32, path_search=PointerSearchConfig(
        relay_width=6, relay_beam=6, relay_terms=budget, relay_control=settings))


def mount(model, rows):
    model.begin_episode()
    model.focus(model.group([model.remember_leaf(row) for row in rows]))


def run_arm(mode, budget, training, tests, capture):
    model = controller(mode, budget)
    history, elapsed = [], 0.
    for query, answer, rows in training:
        mount(model, rows)
        shadow = None
        if capture and mode == "progress":
            # Change only scheduling at this decision. Discard the copy.
            clone = deepcopy(model)
            control = clone.rules.relay_policy.control
            control.config = replace(control.config, goal_order="initial")
            clone.forecast([query], learn=True)
            other = clone.observe_result([query], answer)
            shadow = dict(trace=control.trace, proposals=[p.link.root for p in other.proposed])
        start = perf_counter()
        result = model.forecast([query], learn=True)
        added = model.observe_result([query], answer)
        elapsed += perf_counter() - start
        policy = model.rules.relay_policy
        trace = policy.control.trace
        turns = [step["goal"] for step in trace if step.get("goal")]
        history.append(dict(terms=policy.evaluations, switches=sum(a != b for a, b in zip(turns, turns[1:])),
                            proposals=[describe(model.rules.concepts, p.link.root) for p in added.proposed],
                            revisions=[p.link.root for p in added.proposed], fixed_shadow=shadow,
                            confirmed=len(model.rules.concepts.roots), correct=result.value == answer,
                            trace=trace if capture else []))
    scores = Counter()
    for query, answer, rows in tests:
        mount(model, rows)
        value = model.predict([query])
        scores["abstain" if value is None else "correct" if value == answer else "wrong"] += 1
    return dict(training=history, ms=elapsed * 1000, scores=scores)


def run(args):
    seed, budget, trace_seeds = args
    rng = Random(seed)
    permutation = rng.sample(range(6), 6)
    results = {}
    for scenario in ("near", "far", "trap"):
        state = rng.getstate()
        for position in (0, 2):
            # Keep the same points, query and feedback. Move only the true
            # endpoint. Frozen queries always have distinct answer symbols.
            rng.setstate(state)
            training = [example(rng, permutation, position, scenario, False) for _ in range(6)]
            tests = [example(rng, permutation, rng.randrange(3), scenario, True) for _ in range(32)]
            arms = {name: run_arm(name, budget, training, tests, seed in trace_seeds)
                    for name in ("first", "rotate", "fixed", "progress")}
            results[scenario + str(position)] = arms
    return dict(seed=seed, budget=budget, permutation=permutation, results=results)


def summarize(rows):
    out = {}
    for case in rows[0]["results"]:
        out[case] = {}
        for mode in ("first", "rotate", "fixed", "progress"):
            arms = [r["results"][case][mode] for r in rows]
            scores = sum((a["scores"] for a in arms), Counter())
            steps = [s for a in arms for s in a["training"]]
            summary = dict(scores=scores, online=sum(s["correct"] for s in steps),
                           first_proposed=sum(bool(a["training"][0]["proposals"]) for a in arms),
                           switches=sum(s["switches"] for s in steps),
                           terms=round(sum(s["terms"] for s in steps) / len(arms), 1),
                           ms=round(mean(a["ms"] for a in arms), 2))
            out[case][mode] = summary
            print(case, mode, scores["correct"], scores["wrong"], summary["online"],
                  summary["first_proposed"], summary["switches"], summary["terms"], summary["ms"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/relay_goal.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--start", type=int, default=601)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--trace-seeds", type=int, nargs="*", default=[])
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, [(seed, args.budget, args.trace_seeds)
                                  for seed in range(args.start, args.start+args.seeds)]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summarize(rows), rows=rows), indent=2), encoding="utf-8")
