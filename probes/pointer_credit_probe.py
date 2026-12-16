"""Prequential pointer confirmation under ambiguous and distinct outcomes.

python -m probes.pointer_credit_probe
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from core.arch import PointerSearchConfig, ReferenceRuleController, RelayControlConfig
from probes.feature_relay_probe import describe, evaluate
from probes.relay_goal_probe import mount
from probes.relay_operand_probe import cases, extra_cases


ARMS = {"two": (2, 0), "five": (5, 0), "bits": (2, 2)}


def samples(seed, name):
    if name in ("dense", "dense_unique", "product", "collision"):
        training, tests = extra_cases(seed, name)
        if name.startswith("dense"):
            # Same first six observations as the operand study, then fresh
            # random points. No frozen query ever enters the training stream.
            for block in range(1, 6):
                training.extend(extra_cases(seed + 10000 * block, name)[0])
        return training, tests
    training, tests = cases(seed, name if name in ("near", "trap") else "far")
    if name in ("unique", "mixed", "all"):
        changed = []
        for i, (q, y, rows) in enumerate(training):
            rows = list(rows)
            if name == "all":
                for j in (4, 5):
                    rows[j] = (rows[j][0], y)
            elif name == "unique" or i % 2:
                # Change the other two labels only. Queries, target answers,
                # input coordinates and frozen test sets stay paired.
                for j in (1, 2):
                    rows[j] = (rows[j][0], -j)
            changed.append((q, y, rows))
        training = changed
    return training, tests


def run_arm(training, tests, arm, capture):
    confirmations, bits = ARMS[arm]
    config = PointerSearchConfig(
        relay_width=6, relay_beam=6, relay_terms=128,
        relay_control=RelayControlConfig(probe_terms=8, goal_limit=3,
                                         goal_order="progress", pairing="schedule"),
        min_confirmations=confirmations, min_evidence_bits=bits)
    host = ReferenceRuleController(path_search=config, max_rules=32)
    rules = host.rules
    reports, trace = {}, []
    first, online, wrong, terms = None, 0, 0, 0
    for step, (query, answer, rows) in enumerate(training, 1):
        mount(host, rows)
        result = host.forecast([query], learn=True)
        online += int(result.value == answer)
        wrong += int(result.value is not None and result.value != answer)
        snap, _, _, trials = rules.pending
        entries = {}
        if capture:
            for path, value in trials.items():
                resolved = snap.resolve(path)
                entries[path] = dict(
                    expression=describe(rules.concepts, path.link.root),
                    record=rows.index(snap.records[resolved.trace[-1].record]),
                    counts=snap.terminal_pool(resolved), hit=value == answer)
        host.observe_result([query], answer)
        terms += rules.relay_policy.evaluations
        active = sum(rules.verified(p) for p in rules.evidence)
        if active and first is None:
            first = step
        if capture:
            for path, entry in entries.items():
                if path in rules.evidence:
                    entry.update(bits=rules.evidence[path].bits, verified=rules.verified(path))
            trace.append(dict(step=step, trials=list(entries.values()), active=active))
        if step in (6, len(training)):
            # Test on a copy so even the scratch tree cannot carry over.
            scores = evaluate(deepcopy(host), tests)["scores"]
            reports[str(step)] = dict(first=first, active=active, online=online,
                                      wrong=wrong, terms=terms, frozen=scores)
    return dict(reports=reports, trace=trace)


def run(seed):
    groups = {}
    for name in ("dense", "dense_unique", "collision", "far", "near", "trap",
                 "product", "unique", "mixed", "all"):
        training, tests = samples(seed, name)
        groups[name] = {arm: run_arm(training, tests, arm, seed in (702, 801, 802))
                        for arm in ARMS}
    return dict(seed=seed, groups=groups)


def summarize(rows):
    out = {}
    for name, arms in rows[0]["groups"].items():
        for step in arms["two"]["reports"]:
            group = out[f"{name}_{step}"] = {}
            for arm in ARMS:
                trials = [r["groups"][name][arm]["reports"][step] for r in rows]
                scores = sum((Counter(r["frozen"]) for r in trials), Counter())
                group[arm] = dict(frozen=scores, active=sum(bool(r["active"]) for r in trials),
                                  first=Counter(str(r["first"]) for r in trials),
                                  online=sum(r["online"] for r in trials),
                                  wrong=sum(r["wrong"] for r in trials),
                                  terms=sum(r["terms"] for r in trials))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/pointer_credit/credit.json"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        data = list(pool.map(run, [*range(701, 721), *range(801, 841)]))
    summary = dict(replay=summarize(data[:20]), fresh=summarize(data[20:]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, runs=data), indent=2), encoding="utf8")
    for name, arms in summary["fresh"].items():
        print(name, [(a, r["frozen"]["correct"], r["frozen"]["wrong"], r["online"])
                     for a, r in arms.items()])
