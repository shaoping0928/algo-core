"""Paired tests of residual-triggered internal search after a regime change.

python -m probes.relay_recovery_probe --workers 4
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from unittest.mock import patch

from core.arch import FeaturePoint, PointerSearchConfig, ReferenceRuleController, RelayControlConfig
from core.arch.relay_control import _Innovation, _probe
from probes.feature_relay_probe import Case, evaluate, example
from probes.pointer_search_probe import mount
from probes.relay_control_probe import observations


class _ResidualOnly(_Innovation):
    def observe(self, batches, association):
        return super().observe(batches, None)


def broken(case, perm):
    # Perturb one coordinate of the destination without changing the other
    # observations or the pointers. The planted exact product no longer holds.
    rows = list(case.rows)
    point, label = rows[1]
    x = list(point.values)
    x[perm.index(0)] += 1
    rows[1] = (FeaturePoint(tuple(x)), label)
    return replace(case, rows=tuple(rows))


def sum_case(rng, perm):
    """Transfer check with a different outer operation and fresh translations."""
    a, b, c = rng.sample(range(100, 10000), 3)
    q, y, u, v = rng.sample(range(1 << 50), 4)

    def point(dx, dy):
        x, z, bias = rng.sample(range(100_000, 10_000_000), 3)
        row = (x + dx, x, z + dy, z, bias)
        return FeaturePoint(tuple(row[i] for i in perm))

    rows = ((q, point(a, b)), (point(c, a+b-c), y),
            (point(a, b+2), u), (point(a-3, b), v))
    return Case(q, y, rows, tuple(rng.sample(range(4), 4)))


def data(seed):
    rng = Random(seed)
    perm = rng.sample(range(5), 5)
    bank = observations(rng, perm)
    independent = []
    for _ in range(24):
        case = example(rng, perm, False)
        rows = tuple(tuple(FeaturePoint(tuple(rng.random() for _ in perm))
                           if isinstance(x, FeaturePoint) else x for x in row) for row in case.rows)
        independent.append(replace(case, rows=rows))
    matched = [broken(example(rng, perm, False), perm) for _ in range(24)]
    stream = [example(rng, perm, False) for _ in range(44)]
    add = [sum_case(rng, perm) for _ in range(68)]
    return bank, {"independent": (independent, stream),
                  "matched": (matched, stream),
                  "sum_matched": ([broken(c, perm) for c in add[:24]], add[24:]),
                  "false_shift": (independent, [broken(c, perm) for c in stream])}


def setup(bank, name):
    settings = RelayControlConfig(allow_stop=name != "full",
                                  recover=name in ("recover", "residual", "both"),
                                  probe_terms=8 if name in ("probe", "both", "random") else 0)
    model = ReferenceRuleController(max_rules=32, path_search=PointerSearchConfig(
        relay_width=5, relay_terms=400, relay_beam=8, relay_control=settings))
    model.rules.bind_associations(bank, range(5))
    if name == "residual":
        model.rules.relay_policy.control.innovation = _ResidualOnly()
    return model


def step(model, case):
    mount(model, case.rows, case.order)
    result = model.forecast([case.query], learn=True)
    observation = model.observe_result([case.query], case.answer)
    policy = model.rules.relay_policy
    trace = policy.control.trace
    stop = trace[-1] if trace else {}
    probes = [x for x in trace if x.get("action", (None,))[-1] == "diverse"]
    return dict(terms=policy.evaluations, stop=stop.get("stop"), shift=stop.get("shift"),
                probed=sum(x["terms"] for x in probes), match=any(x["observed"][2] for x in probes),
                reopened=stop.get("reopened", False), proposed=len(observation.proposed),
                verified=len(model.rules.concepts.roots), correct=result.value == case.answer,
                wrong=result.value is not None and result.value != case.answer)


def run(seed):
    bank, scenarios = data(seed)
    report = {}
    for scenario, (before, stream) in scenarios.items():
        report[scenario] = {}
        for name in ("prior", "residual", "recover", "random", "probe", "both", "full"):
            model = setup(bank, name)
            rng = Random(seed)
            def random_probe(groups, graph, fresh, limit):
                # Same trigger, same number of terms, uniform untried candidates.
                size = len(_probe(groups, graph, fresh, limit))
                return rng.sample([e for queue in groups.values() for e in queue], size)

            ablation = (patch("core.arch.relay_control._probe", random_probe)
                        if name == "random" else nullcontext())
            with ablation:
                pre = [step(model, case) for case in before]
                post = [step(model, case) for case in stream[:12]]
            scores = evaluate(model, stream[12:])["scores"]
            report[scenario][name] = dict(
                before=pre, after=post, frozen=scores,
                first_verified=next((i for i, s in enumerate(post, 1) if s["verified"]), None))
    return dict(seed=seed, report=report)


def summarize(rows):
    output = {}
    for scenario, arms in rows[0]["report"].items():
        output[scenario] = {}
        reference = [r["report"][scenario]["prior"]["first_verified"] or 13 for r in rows]
        for name in arms:
            items = [r["report"][scenario][name] for r in rows]
            times = [v["first_verified"] or 13 for v in items]
            changes = Counter("earlier" if t < base else "later" if t > base else "same"
                              for t, base in zip(times, reference))
            values = dict(confirmed=sum(t <= 12 for t in times),
                          timing=Counter(times), median=median(times), paired=changes,
                          frozen=sum((v["frozen"] for v in items), Counter()))
            for phase in ("before", "after"):
                steps = [s for v in items for s in v[phase]]
                values[phase] = dict(mean_terms=mean(sum(s["terms"] for s in v[phase]) for v in items),
                                     reopened=sum(s["reopened"] for s in steps),
                                     probed=sum(s["probed"] for s in steps),
                                     matches=sum(s["match"] for s in steps),
                                     proposals=sum(s["proposed"] for s in steps),
                                     correct=sum(s["correct"] for s in steps),
                                     wrong=sum(s["wrong"] for s in steps))
            output[scenario][name] = values
            print(scenario, name, values["timing"], changes, values["before"]["mean_terms"],
                  values["after"]["mean_terms"], values["after"]["correct"], values["frozen"])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/relay_recovery.json"))
    parser.add_argument("--start", type=int, default=501)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.seeds)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, seeds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summarize(rows), rows=rows), indent=2),
                        encoding="utf-8")
