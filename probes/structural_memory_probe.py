"""Incidental feature reuse across two tasks with disjoint observations.

python -m probes.structural_memory_probe
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from core.arch import PointerSearchConfig, ReferenceRuleController, RelayControlConfig
from probes.feature_relay_probe import describe, evaluate, example, mount
from probes.pointer_credit_probe import samples


def controller(enabled, width=5, terms=400, beam=8, confirmations=5):
    control = RelayControlConfig(probe_terms=8, goal_limit=3, goal_order="progress",
                                 pairing="schedule")
    config = PointerSearchConfig(relay_width=width, relay_beam=beam, relay_terms=terms,
                                 relay_control=control, min_evidence_bits=2,
                                 structure_width=6 if enabled else 0,
                                 structure_confirmations=confirmations)
    return ReferenceRuleController(max_rules=32, path_search=config)


def episodes(seed):
    rng = Random(seed)
    permutation = rng.sample(range(5), 5)
    a, b, test_a, test_b = [
        [example(rng, permutation, transfer) for _ in range(size)]
        for transfer, size in ((False, 6), (True, 6), (False, 32), (True, 32))]
    shared = [replace(case, rows=(case.rows[0], *((point, case.answer)
                                                 for point, _ in case.rows[1:]))) for case in a]
    return a, shared, b, test_a, test_b


def observe(model, case, block=False):
    mount(model, case.rows, case.order)
    rules = model.rules
    bank = rules.structure
    if block:
        # Suppress internal operands for this snapshot only. Probes remain
        # registered, and ordinary verified roots retain all permissions.
        roots, bank.roots = bank.roots, ()
    result = model.forecast([case.query], learn=True)
    if block:
        bank.roots = roots
    new = model.observe_result([case.query], case.answer)
    return dict(terms=rules.relay_policy.evaluations, correct=result.value == case.answer,
                proposed=len(new.proposed), active=len(rules.concepts.roots),
                operands=len(bank.roots) if bank else 0)


def transfer(first, second, test_a, test_b, mode):
    model = controller(mode != "off", confirmations=3 if mode == "three" else 5)
    history = [observe(model, c) for c in first]
    rules = model.rules
    bank = rules.structure
    prior = set(bank.roots if bank else ()) - set(rules.concepts.roots)
    expressions = [describe(rules.concepts, root) for root in sorted(prior)]
    before = evaluate(model, test_a)["scores"]
    later = [observe(model, c, mode == "blocked") for c in second]
    frozen = evaluate(model, test_b, prior)
    trace = frozen["trace"]
    return dict(first=history, second=later, expressions=expressions, before=before,
                after=frozen["scores"], example=trace["expression"] if trace else None)


def noise(seed, scenario, enabled, *, model=None):
    training, tests = samples(seed, scenario)
    if model is None:
        model = controller(enabled, width=6, terms=128, beam=6)
    counts = Counter()
    for query, answer, rows in training:
        mount(model, rows, range(len(rows)))
        pred = model.forecast([query], learn=True)
        model.observe_result([query], answer)
        rules = model.rules
        counts["internal_steps"] += int(bool(rules.structure and rules.structure.roots))
        counts["online_wrong"] += int(pred.value is not None and pred.value != answer)
    counts["internal"] = int(bool(rules.structure and rules.structure.roots))
    counts.update(evaluate(model, tests)["scores"])
    return counts


def run(seed):
    a, shared, b, ta, tb = episodes(seed)
    arms = {mode: transfer(shared, b, ta, tb, mode)
            for mode in ("off", "blocked", "on", "three")}
    arms.update({"distinct_" + mode: transfer(a, b, ta, tb, mode) for mode in ("off", "on")})
    controls = {name + suffix: noise(seed, name, enabled)
                for name in ("dense", "dense_unique")
                for enabled, suffix in ((False, "_off"), (True, "_on"))}
    return dict(seed=seed, transfer=arms, controls=controls)


def summarize(rows):
    total = {}
    for mode in rows[0]["transfer"]:
        results = [r["transfer"][mode] for r in rows]
        summary = Counter()
        for r in results:
            summary.update(r["after"])
            summary["first_used"] += 32 - r["before"]["abstain"]
            summary["internal"] += bool(r["expressions"])
            for phase in ("first", "second"):
                summary[phase + "_terms"] += sum(s["terms"] for s in r[phase])
        total[mode] = summary
    for mode in rows[0]["controls"]:
        total[mode] = sum((Counter(r["controls"][mode]) for r in rows), Counter())
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1001)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/structural_memory.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, range(args.start, args.start + args.seeds)))
    summary = summarize(rows)
    print(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2), encoding="utf8")
