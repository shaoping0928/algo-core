"""Does prequential credit keep an operand useful after intervening tasks?

python -m probes.relay_retention_probe
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from core.arch import FeaturePoint, ReferenceRuleController
from probes.feature_relay_probe import Case, describe, evaluate, example
from probes.structural_memory_probe import controller, episodes, noise, observe


def learner(width, window, search="standard"):
    config = replace(controller(True).rules.config, structure_width=width, reuse_window=window,
                     structure_search=search)
    return ReferenceRuleController(path_search=config, max_rules=32)


def product_cases(seed, count=38):
    """Recombine the first stage's two differences with a third factor."""
    permutation = Random(seed).sample(range(5), 5)
    rng = Random(seed + 110000)

    def point(dx, dy, bias):
        x, y = rng.sample(range(100000, 10000000), 2)
        values = x + dx, x, y + dy, y, bias
        return FeaturePoint(tuple(values[i] for i in permutation))

    def sample():
        a, b, c, d = rng.sample(range(10, 100), 4)
        while a*b == c*d:
            a, b, c, d = rng.sample(range(10, 100), 4)
        k = rng.randrange(100, 500)
        q, y, j, l = rng.sample(range(1 << 50), 4)
        rows = ((q, point(a, b, k*c*d)), (point(c, d, k*a*b), y),
                (point(a, b+1, k*c*d+1), j), (point(a+1, b, k*c*d+2), l))
        return Case(q, y, rows, tuple(rng.sample(range(4), 4)))

    return [sample() for _ in range(count)]


def finish(model, cases, previous, capture):
    history = [observe(model, c) for c in cases[:6]]
    report = evaluate(model, cases[6:], previous)
    row = dict(terms=sum(step["terms"] for step in history),
               online=sum(step["correct"] for step in history),
               first=int(bool(history[0]["proposed"])), **report["scores"])
    detail = {}
    if capture:
        detail = dict(history=history, expression=(report["trace"] or {}).get("expression"))
    return row, detail


def arm(seed, width, window, capture=False, search="standard"):
    model = learner(width, window, search)
    _, shared, transfer, _, _ = episodes(seed)
    rules = model.rules
    bank = rules.structure
    for case in shared:
        observe(model, case)
    previous = set(bank.roots)
    # An evaluation label only. No expression or root is passed to training.
    products = {k for k in previous if rules.concepts.nodes[k]["op"] == "mul"}
    records = []
    for case in transfer:
        step = observe(model, case)
        if capture:
            records.append(dict(step, balance={describe(rules.concepts, k): s.balance
                                                for k, s in bank.candidates.items() if s.reuse}))

    distractors = episodes(seed + 9000)[1]
    interference = [observe(model, case) for case in distractors]
    counts = dict(held=int(bool(products.intersection(bank.roots))),
                  interference_terms=sum(s["terms"] for s in interference),
                  operands=len(bank.roots), credited=sum(bool(s.reuse) for s in bank.candidates.values()))
    details = {}
    if capture:
        details.update(validation=records,
                       after_interference=[describe(rules.concepts, k) for k in bank.roots])
    # Two independent continuations from the identical checkpoint. One needs
    # the old relation again. The other follows the intervening permutation.
    rng = Random(seed + 210000)
    perm = Random(seed + 9000).sample(range(5), 5)
    alternate = [example(rng, perm, True) for _ in range(38)]
    for label, stream in (("return", product_cases(seed)), ("shift", alternate)):
        row, trace = finish(deepcopy(model), stream, products, capture)
        counts.update({label + "_" + k: v for k, v in row.items()})
        if capture:
            details[label] = trace
    return dict(counts=counts, trace=details)


def run(item):
    seed, capture = item
    arms = {f"slots{w}_window{n}": arm(seed, w, n, capture)
            for w, n in ((3, 0), (3, 16), (3, 4), (6, 0), (6, 16))}
    for w in (3, 6):
        for n in (0, 16):
            for mode in ("coverage", "rotate"):
                arms[f"slots{w}_window{n}_{mode}"] = arm(seed, w, n, capture, mode)
    return dict(seed=seed, arms=arms)


def run_noise(item):
    seed, _ = item
    arms = {}
    for window, search in ((0, "standard"), (16, "standard"), (16, "rotate")):
        for name in ("dense", "dense_unique"):
            config = replace(controller(True, width=6, terms=128, beam=6).rules.config,
                             structure_width=3, reuse_window=window, structure_search=search)
            model = ReferenceRuleController(max_rules=32, path_search=config)
            counts = noise(seed, name, True, model=model)
            arms[f"{name}_{window}_{search}"] = dict(counts=counts)
    return dict(seed=seed, arms=arms)


def summarize(rows):
    return {name: sum((Counter(r["arms"][name]["counts"]) for r in rows), Counter())
            for name in rows[0]["arms"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1201)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("results/relay_retention_noise.json" if args.noise
                        else "results/relay_retention.json")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_noise if args.noise else run,
                             ((seed, seed == args.start)
                              for seed in range(args.start, args.start + args.seeds))))
    summary = summarize(rows)
    print(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2), encoding="utf8")
