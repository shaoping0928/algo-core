"""Paired internal search, fresh episodes, held-out columns and feedback.

python -m probes.relay_control_probe
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np

from core.arch import (EdgeBank, FeaturePoint, Node, NodeBank, PointerSearchConfig,
                       ReferenceRuleController, RelayControlConfig, Signal, State)
from probes.feature_relay_probe import Case, example, evaluate
from probes.pointer_search_probe import mount


def observations(rng, permutation):
    """Separate unlabeled stream; only one latent source changes per frame."""
    width = len(permutation)
    nodes = NodeBank([Node(i, str(i), "observed", i, i+1, True) for i in range(width)])
    bank = EdgeBank(record_action=False, record_transition=False)
    x = np.zeros(width)
    sources = [(0, 1), (2, 3)] + [(k,) for k in range(4, width)]
    for _ in range(max(32, 8 * len(sources))):
        y = x.copy()
        for k in rng.choice(sources):
            y[k] += rng.uniform(1, 10)
        bank.observe_state_transition(nodes, State(x[permutation]), State(y[permutation]),
                                      0, Signal())
        x = y
    return bank


def arm(name, budget, bank, shuffled, depth=2):
    settings = None if name == "heuristic" else RelayControlConfig(
        learn=name != "fixed", allow_stop=name != "no_cost_stop")
    model = ReferenceRuleController(max_rules=32, path_search=PointerSearchConfig(
        relay_width=len(shuffled), relay_terms=budget, relay_depth=depth,
        relay_beam=8, relay_control=settings))
    if name not in ("heuristic", "no_graph"):
        model.rules.bind_associations(bank, shuffled if name == "shuffled" else range(len(shuffled)))
    return model


def learn(model, cases, capture, reset=False):
    policy = model.rules.relay_policy
    summary, logs = Counter(), []
    for case in cases:
        mount(model, case.rows, case.order)
        if reset:
            policy.control.effects.clear()
        start = perf_counter()
        result = model.forecast([case.query], learn=True)
        added = model.observe_result([case.query], case.answer)
        summary["ms"] += 1000 * (perf_counter() - start)
        summary["terms"] += policy.evaluations
        summary["correct"] += int(result.value == case.answer)
        summary["proposed"] += len(added.proposed)
        trace = policy.control.trace if policy.control else []
        for item in trace:
            if "stop" in item:
                summary[item["stop"]] += 1
            elif "action" in item:
                summary["batches"] += 1
                summary["squared_error"] += (item["expected"][2] - item["observed"][2]) ** 2
        if capture:
            logs.append(dict(answer=case.answer, prediction=result.value, trace=trace,
                             intermediates=policy.trace, terms=policy.evaluations,
                             proposed=len(added.proposed), verified=len(model.rules.concepts.roots)))
    return dict(summary=summary, logs=logs)


def run(seed, budget, capture=False):
    rng = Random(seed)
    permutation = rng.sample(range(5), 5)
    first, second = [[example(rng, permutation, t) for _ in range(6)] for t in (False, True)]
    tests = [[example(rng, permutation, t) for _ in range(32)] for t in (False, True)]
    bank = observations(rng, permutation)
    shuffled = rng.sample(range(5), 5)
    report = {}
    for name in rng.sample(ARMS, len(ARMS)):
        model = arm(name, budget, bank, shuffled)
        a = learn(model, first, capture, reset=name == "within")
        prior = set(model.rules.concepts.roots)
        b = learn(model, second, capture, reset=name == "within")
        report[name] = dict(a=a, b=b, first=evaluate(model, tests[0])["scores"],
                            second=evaluate(model, tests[1], prior)["scores"])
    return dict(seed=seed, permutation=permutation, budget=budget, arms=report)


ARMS = ["heuristic", "fixed", "within", "no_cost_stop", "no_graph", "shuffled", "adaptive"]


def sparse_case(rng, perm):
    """The same two coordinates vary together, only their difference joins."""
    def point(delta):
        x = rng.sample(range(1_000_000), len(perm))
        x[0] = x[1] + delta
        return FeaturePoint(tuple(x[i] for i in perm))
    q, a, b, c = rng.sample(range(1 << 50), 4)
    d, e, f = rng.sample(range(1, 10000), 3)
    rows = ((q, point(d)), (point(d), a), (point(e), b), (point(f), c))
    return Case(q, a, rows, tuple(rng.sample(range(4), 4)))


def stress(seed):
    rng = Random(seed)
    perm = rng.sample(range(12), 12)
    bank = observations(rng, perm)
    shuffled = rng.sample(range(12), 12)
    examples = [sparse_case(rng, perm) for _ in range(38)]
    graph = {}
    for name in ("adaptive", "shuffled", "no_graph"):
        model = arm(name, 32, bank, shuffled, depth=1)
        log = learn(model, examples[:6], False)
        graph[name] = dict(terms=log["summary"]["terms"],
                           scores=evaluate(model, examples[6:])["scores"])

    perm = rng.sample(range(5), 5)
    bank = observations(rng, perm)
    noise = []
    for _ in range(24):
        # Independent measurements for each record; the terminal is arbitrary.
        points = [FeaturePoint(tuple(rng.random() for _ in perm)) for _ in range(4)]
        rows = ((0, points[0]), (points[1], 1), (points[2], 2), (points[3], 3))
        noise.append(Case(0, rng.choice((1, 2, 3)), rows, tuple(rng.sample(range(4), 4))))
    shifted = [example(rng, perm, False) for _ in range(44)]
    recovery = {}
    for name in ("adaptive", "no_cost_stop"):
        model = arm(name, 400, bank, perm)
        before = learn(model, noise, False)["summary"]
        after = learn(model, shifted[:12], True)
        recovery[name] = dict(noise=before, recovery=after["summary"],
                              first_verified=next((i for i, s in enumerate(after["logs"], 1)
                                                   if s["verified"]), None),
                              scores=evaluate(model, shifted[12:])["scores"])
    return dict(seed=seed, graph=graph, recovery=recovery)


def stress_summary(rows):
    for key in ("graph", "recovery"):
        for name in rows[0][key]:
            values = [r[key][name] for r in rows]
            scores = sum((v["scores"] for v in values), Counter())
            if key == "recovery":
                noise = sum((v["noise"] for v in values), Counter())
                terms = noise["terms"] / len(values)
                print("noise", name, "mean terms", terms, "cost stops", noise["cost"],
                      "proposed", noise["proposed"])
                print(key, name, scores, "first verified", Counter(v["first_verified"] for v in values))
            else:
                print(key, name, scores, "mean terms", sum(v["terms"] for v in values) / len(values))


def summarize(rows):
    summaries = {}
    for name in ARMS:
        arms = [row["arms"][name] for row in rows]
        totals = [a["a"]["summary"] + a["b"]["summary"] for a in arms]
        overall = sum(totals, Counter())
        summaries[name] = dict(
            first=sum((a["first"] for a in arms), Counter()),
            second=sum((a["second"] for a in arms), Counter()),
            mean_terms=overall["terms"] / len(rows),
            median_ms=round(median(t["ms"] for t in totals), 2),
            cost_stops=overall["cost"], resolved=overall["resolved"],
            brier=(round(overall["squared_error"] / overall["batches"], 4)
                   if overall["batches"] else None))
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/relay_control.json"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--start", type=int, default=301)
    args = parser.parse_args()
    results = {}
    for budget in (400, 160):
        rows = [run(seed, budget, capture=seed == args.start)
                for seed in range(args.start, args.start+args.seeds)]
        results[budget] = dict(summary=summarize(rows), rows=rows)
        for name, scores in results[budget]["summary"].items():
            print(budget, name, scores)
    results["stress"] = [stress(seed) for seed in range(args.start, args.start+args.seeds)]
    stress_summary(results["stress"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
