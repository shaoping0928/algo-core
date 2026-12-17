"""Paired memory routing and admission after a change of context.

python -m probes.relay_recall_probe
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from core.arch import ReferenceRuleController
from probes.feature_relay_probe import describe, evaluate, example, mount
from probes.relay_retention_probe import learner, product_cases
from probes.structural_memory_probe import controller, episodes, noise, observe


ARMS = {"rotate": ("rotate", False), "admit": ("rotate", True),
        "recall": ("recall", False), "both": ("recall", True),
        "explore": ("explore", True)}


def configure(model, arm):
    mode, admit = ARMS[arm]
    rules = model.rules
    rules.config = replace(rules.config, structure_search=mode, evidence_retention=admit)
    rules.structure.search = mode


def prepare(seed, arm="rotate"):
    model = learner(3, 16, "rotate")
    configure(model, arm)
    _, shared, transfer, _, _ = episodes(seed)
    for case in shared + transfer + episodes(seed + 9000)[1]:
        observe(model, case)
    rng = Random(seed + 210000)
    permutation = Random(seed + 9000).sample(range(5), 5)
    shift = [example(rng, permutation, True) for _ in range(38)]
    return model, {"shift": shift, "return": product_cases(seed)}


def step(model, case, capture=False):
    mount(model, case.rows, case.order)
    rules = model.rules
    pred = model.forecast([case.query], learn=True)
    snapshot = rules.pending[0]
    index = snapshot.relays
    added = model.observe_result([case.query], case.answer).proposed
    retrieved = set(index.private_seeds) - set(index.internal_roots)
    used = any(retrieved.intersection(rules.evidence[p].borrowed) for p in added)
    if index.probe_seed is not None and any(
            p.link and p.link.root == index.probe_seed for p in added):
        raise AssertionError("tentative seed received a direct path")
    counts = dict(terms=rules.relay_policy.evaluations, slots=len(index.private_seeds),
                  scans=sum(t["scanned"] for t in index.recall_trace),
                  recalled=int(bool(retrieved)), used=int(used),
                  probes=int(index.probe_seed is not None),
                  probe_used=int(any(index.probe_seed in rules.evidence[p].borrowed for p in added)),
                  produced=snapshot.proposal_count, admitted=len(added),
                  online=int(pred.value == case.answer),
                  online_wrong=int(pred.value is not None and pred.value != case.answer))
    if counts["slots"] > rules.config.structure_width or counts["terms"] > rules.config.relay_terms:
        raise AssertionError("budget exceeded")
    trace = {}
    if capture:
        def expressions(keys):
            return [describe(index.graph, k) for k in keys]
        trace = dict(**counts, fallback=expressions(index.internal_roots),
                     selected=expressions(index.private_seeds), lookups=index.recall_trace,
                     proposals=expressions(p.link.root for p in added if p.link))
    return counts, trace


def branch(initial, cases, arm, capture):
    host = deepcopy(initial)
    configure(host, arm)
    totals, trace = Counter(), []
    for i, case in enumerate(cases[:6]):
        row, detail = step(host, case, capture)
        totals.update(row)
        if not i:
            for k in ("recalled", "used", "produced", "admitted", "probes", "probe_used"):
                totals["first_" + k] = int(bool(row[k]))
        if capture:
            trace.append(detail)
    frozen = evaluate(host, cases[6:])
    totals.update(frozen["scores"])
    return dict(counts=totals, trace=trace,
                expression=(frozen["trace"] or {}).get("expression") if capture else None)


def run(item):
    seed, capture = item
    model, streams = prepare(seed)
    arms = {f"{name}_{mode}": branch(model, cases, mode, capture)
            for name, cases in streams.items() for mode in ARMS}
    return dict(seed=seed, arms=arms)


def from_start(item):
    seed, capture = item
    arms = {}
    for mode in ARMS:
        model, streams = prepare(seed, mode)
        for name, cases in streams.items():
            arms[f"{name}_{mode}"] = branch(model, cases, mode, capture)
    return dict(seed=seed, arms=arms)


def controls(item):
    seed, _ = item
    arms = {}
    for scenario in ("dense", "dense_unique"):
        for mode in ARMS:
            config = replace(controller(True, width=6, terms=128, beam=6).rules.config,
                             structure_width=3, reuse_window=16)
            model = ReferenceRuleController(max_rules=32, path_search=config)
            configure(model, mode)
            arms[f"{scenario}_{mode}"] = dict(counts=noise(seed, scenario, True, model=model))
    return dict(seed=seed, arms=arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=1601)
    p.add_argument("--seeds", type=int, default=40)
    p.add_argument("--workers", type=int, default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--noise", action="store_true")
    mode.add_argument("--from-start", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out is None:
        suffix = "_noise" if args.noise else "_full" if args.from_start else ""
        args.out = Path(f"results/relay_recall_{args.start}{suffix}.json")
    with ProcessPoolExecutor(args.workers) as pool:
        worker = controls if args.noise else from_start if args.from_start else run
        rows = list(pool.map(worker,
                             ((s, s == args.start) for s in range(args.start, args.start + args.seeds))))
    summary = {k: sum((r["arms"][k]["counts"] for r in rows), Counter()) for k in rows[0]["arms"]}
    for k, v in summary.items():
        print(k, v["correct"], v["wrong"], v["terms"], v["first_used"], v["first_admitted"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2), encoding="utf8")
