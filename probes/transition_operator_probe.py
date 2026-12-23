"""Matched, online transfer of a discovered transition to new argument roles.

Run with python -m probes.transition_operator_probe. Each arm gets the same
observations, search schedule, trial slots and expanded program budget. The
extra computational cost of binding learned operators is reported separately.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from core.arch import ResidualRuleSearch, TransitionOperatorConfig


SEARCH = dict(window=12, width=6, interval=12, trials=3, confirmations=4, capacity=16)
ARMS = dict(original=None, learned=TransitionOperatorConfig(),
            wider=TransitionOperatorConfig(proposals=125))
# a+b is commutative. Exclude the task that can simply reuse the original
# expression at its old input positions. Keep all 11 other argument choices.
BINDINGS = tuple(p for p in permutations(range(4)) if p[0] < p[1] and p != (0, 1, 2, 3))


def target(x, binding):
    a, b, c, d = binding
    return (x[a] + x[b]) * x[c] + x[d]


def run_arm(seed, binding, config):
    start = perf_counter()
    model = ResidualRuleSearch(**SEARCH, operator_config=config)
    rng = Random(seed)

    def row():
        return tuple(rng.uniform(.5, 1.5) for _ in range(4))

    for i in range(96):
        x = row()
        model.predict(x, 0., learn=True)
        model.settle((x[0] + x[1]) * x[2] if i < 60 else target(x, binding))
    elapsed = perf_counter() - start
    errors = []
    for _ in range(128):
        x = row()
        errors.append(abs(model.predict(x, 0.) - target(x, binding)))
    bank = model.operator_bank
    return dict(seed=seed, binding=binding, train_seconds=elapsed, mae=mean(errors),
                exact=sum(e < 1e-10 for e in errors), total=len(errors),
                active=model.active(), stats=dict(bank.stats) if bank else {},
                proposals=sum(e["action"] == "propose" for e in model.events),
                trace=[e for e in model.events if e["action"] == "active"
                       or (e["action"] == "propose" and e["step"] == 72
                           and "transition_operators" in e)])


def summarize(results):
    stats = Counter()
    for r in results:
        stats.update(r["stats"])
    return dict(runs=len(results), all_exact=sum(r["exact"] == r["total"] for r in results),
                exact=sum(r["exact"] for r in results), total=sum(r["total"] for r in results),
                mae=mean(r["mae"] for r in results),
                train_seconds=sum(r["train_seconds"] for r in results),
                proposals=sum(r["proposals"] for r in results), operators=dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    runs = {name: [] for name in ARMS}
    for seed in range(args.seed, args.seed + args.seeds):
        for binding in BINDINGS:
            for name, config in ARMS.items():
                runs[name].append(run_arm(seed, binding, config))
    summary = {name: summarize(data) for name, data in runs.items()}
    by_binding = {"".join(map(str, p)): {
        name: summarize([r for r in data if r["binding"] == p]) for name, data in runs.items()
    } for p in BINDINGS}
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(
            search=SEARCH, arms={k: asdict(v) if v else None for k, v in ARMS.items()},
            summary=summary, by_binding=by_binding, runs=runs), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
