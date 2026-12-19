"""Trace exact concept revisions from discovery to selection on other trajectories.

Replay the donor first. In a separate shadow arm, append only its promoted
concept definitions at binding time. No source coefficients, actions, rule
evidence, graph addresses or permissions enter the recipient's learner.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from unittest.mock import patch

from core.arch import concepts
from core.arch.property_memory import PropertyMemory, _lower
from core.arch.residual_search import ResidualRuleSearch, _supported_gain
from probes.property_concept_gain import ROOT, OLD, FRESH, train


def verdict(learner, rule, records):
    """Record each actual test separately. The production verdict takes precedence."""
    n = learner.window
    assert len(records) == 2*n
    def halves(values):
        return [fsum(values[:n]), fsum(values[n:])]
    inc = [s.increment for s in records]
    base = [s.gain for s in records]
    checks = list(zip(*(s.margins for s in records), strict=True))
    child = halves(checks.pop())
    k = learner.library.min_confirmations
    prop = rule.metadata["property"]
    windows = dict(incumbent=halves(inc), background=halves(base), child=child)
    passed = dict(revision=prop["revision"] == learner.archive.revision,
                  incumbent=min(windows["incumbent"]) > 0,
                  background=min(windows["background"]) > 0,
                  child=min(child) >= 0 and max(child) > 0,
                  support=sum((v > 0) - (v < 0) for v in base) >= k,
                  precision=_supported_gain(inc))
    if "property_null" in rule.metadata:
        null = checks.pop()
        windows["bias"] = halves(null)
        passed["bias"] = min(sum(null[:n]), sum(null[n:])) > 0 and sum(v > 0 for v in null) >= k
    if checks:
        passed["branches"] = all(min(sum(v[:n]), sum(v[n:])) > 0 and
                                 sum(z > 0 for z in v) >= k for v in checks)
    return dict(failed=[key for key, ok in passed.items() if not ok], windows=windows)


def trace(seed, donor=()):
    propose, expand = concepts._propose, concepts._expand
    bind, event = PropertyMemory.bind_concepts, PropertyMemory._event
    settle = ResidualRuleSearch._commit_settlement
    fits, pools, bindings, rules, successful = [], [], [], {}, {}
    evidence = defaultdict(list)

    def collect(graph, *args, **kwargs):
        result = expand(graph, *args, **kwargs)
        pools.append(set(result[0]))
        return result

    def choose(graph, *args, **kwargs):
        with patch.object(concepts, "_expand", collect):
            roots = propose(graph, *args, **kwargs)
        fits.append(list(roots))
        return roots

    def access(mem, inputs, *graphs):
        bind(mem, inputs, *graphs)
        bindings.append(dict(width=inputs, native=[c.revision for c in mem.concepts],
                             terms=[c.term for c in mem.concepts]))
        # Shadow intervention on the rule operand pool only. The frame
        # predictor and stage assignments must remain exactly unchanged.
        mem.concepts = tuple(dict.fromkeys((*mem.concepts, *donor)))

    def capture(mem, m, action, **kw):
        event(mem, m, action, **kw)
        p = kw["property"]
        if not p["concept"]:
            return
        key = m.target, kw["rule_id"]
        if action == "propose":
            rules[key] = dict(target=m.target, born=m.clock, revision=p["concept"],
                              route=p["route"], term=kw["term"], round=len(bindings)+1)
        elif action == "promote":
            rules[key]["promoted"] = m.clock
            c = m.library.get_rule(kw["rule_id"]).metadata["property_operand"]
            successful[c.revision] = c

    def watch(m, fact, scores):
        for s in scores:
            key = m.target, s.rule.rule_id
            if key in rules and s.rule.status == "candidate":
                evidence[key].append(s)
                if len(evidence[key]) == 2*m.window:
                    rules[key].update(verdict(m, s.rule, evidence.pop(key)))
        return settle(m, fact, scores)

    with (patch.object(concepts, "_propose", choose),
          patch.object(PropertyMemory, "bind_concepts", access),
          patch.object(PropertyMemory, "_event", capture),
          patch.object(ResidualRuleSearch, "_commit_settlement", watch)):
        trajectory, predictions, _, _ = train(seed, True)
    assert len(fits) == len(pools) == len(bindings) == 4
    positions = [t[:3] for t in trajectory if t[-1]]
    digest = sha256()
    for pos, (facts, _, selected) in zip(positions, predictions, strict=True):
        digest.update(repr((pos, facts)).encode())
        for target, selection in selected.items():
            if selection.get("property", {}).get("concept"):
                trial = rules[target, selection["rule_id"]]
                assert trial["promoted"] < facts[0]
                trial.setdefault("used", []).append(facts[0])
    for trial in rules.values():
        if "promoted" in trial:
            assert not trial["failed"] and trial["born"] + 64 == trial["promoted"]
    return dict(seed=seed, digest=digest.hexdigest(), trials=list(rules.values()),
                bindings=bindings, fits=fits), pools, successful, trajectory, predictions


def tally(trials):
    out = Counter()
    failures = Counter()
    for r in trials:
        out["issued"] += 1
        out["used"] += len(r.get("used", ()))
        if "failed" not in r:
            out["unfinished"] += 1
            continue
        out["settled"] += 1
        failures.update(r["failed"])
        if "promoted" in r:
            out["promoted"] += 1
        if "revision" in r["failed"]:
            continue
        out["same_version"] += 1
        if not {"background", "incumbent"}.intersection(r["failed"]):
            out["beats_both"] += 1
            if not {"child", "bias", "branches"}.intersection(r["failed"]):
                out["beats_references"] += 1
                if not r["failed"]:
                    out["all_tests"] += 1
    return dict(counts=out, overlapping_failures=failures)


def compare(seed, donor, reference):
    native, pools, _, a, left = reference
    extra, other_pools, _, b, right = trace(seed, donor)
    assert a == b and native["digest"] == extra["digest"]
    assert pools == other_pools and native["bindings"] == extra["bindings"]
    roots = {c.revision for c in donor}
    presence = [dict(pool=sorted(pool & roots), shortlisted=sorted(set(fit) & roots),
                     available=sorted(set(binding["native"]) & roots))
                for pool, fit, binding in zip(pools, native["fits"], native["bindings"], strict=True)]
    losses, cases, direct = [], [], []
    for (facts, p, _), (other, q, choices) in zip(left, right, strict=True):
        assert facts == other
        for i, (u, v, actual) in enumerate(zip(p, q, facts[-1], strict=True)):
            change = (u-actual)**2 - (v-actual)**2
            losses.append(((u-actual)**2, (v-actual)**2))
            if choices.get(i, {}).get("property", {}).get("concept") in roots:
                direct.append(change)
            if change:
                cases.append(dict(step=facts[0], coordinate=i, actual=actual, native=u, extra=v,
                                  gain=change, chosen=choices.get(i, {}).get("expression")))
    return dict(seed=seed, facts=native["digest"], presence=presence,
                native_roots=native["bindings"], native=native["trials"], extra=extra["trials"],
                outputs=len(losses), mse=[fsum(c)/len(losses) for c in zip(*losses)],
                direct_selections=len(direct), direct_gain=fsum(direct),
                changes=len(cases), biggest=sorted(cases, key=lambda r: -abs(r["gain"]))[:3])


def shifted(donor, width, dimensions, offset):
    """Cyclically rename channels within each time slice without changing lags."""
    graph = concepts.ConceptGraph()
    assert width % dimensions == 0
    for c in donor:
        op, *inputs = c.term
        if op != "mul" or len(inputs) != 2:
            raise ValueError("matched controls require two-input products")
        leaves = []
        for name in inputs:
            lag, channel = divmod(int(name.removeprefix("x")), dimensions)
            column = lag * dimensions + (channel + offset) % dimensions
            leaves.append(graph.add("input", value=column))
        graph.roots.append(graph.add(op, *leaves))
    values = tuple(_lower(graph, width))
    assert len(set(values)) == len(donor) and set(values).isdisjoint(donor)
    return values


def run(job):
    seed, arms, width = job
    reference = trace(seed)
    assert {b["width"] for b in reference[0]["bindings"]} == {width}
    return {key: compare(seed, operands, reference) for key, operands in arms.items()}


def summarize(rows, roots):
    result = dict(seeds=len(rows))
    for arm in ("native", "extra"):
        trials = [r for row in rows for r in row[arm]]
        result[arm] = tally(trials)
        result[arm]["donor_only"] = tally([r for r in trials if r["revision"] in roots])
    eligible = [p for row in rows for p in row["presence"][:-1]]
    result["fit_rounds_before_last_collection"] = len(eligible)
    result["presence"] = {key: sum(len(p[key]) for p in eligible) for key in eligible[0]}
    n = sum(row["outputs"] for row in rows)
    result["outputs"] = n
    result["mse"] = [fsum(r["mse"][k]*r["outputs"] for r in rows)/n for k in range(2)]
    result["direct_selections"] = sum(r["direct_selections"] for r in rows)
    result["direct_gain"] = fsum(r["direct_gain"] for r in rows)
    result["net_sse_gain"] = fsum((r["mse"][0]-r["mse"][1])*r["outputs"] for r in rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, default=12101)
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[*OLD, *FRESH])
    parser.add_argument("--out", type=Path, default=ROOT/"property_root_transfer.json")
    args = parser.parse_args()
    source, _, successful, _, forecasts = trace(args.source)
    if not successful:
        parser.error("source has no promoted concepts")
    width, = {b["width"] for b in source["bindings"]}
    recipients = list(dict.fromkeys(s for s in args.seeds if s != args.source))
    if not recipients:
        parser.error("provide an independent recipient")
    arms = {"donor": tuple(successful.values())}
    if args.controls:
        for offset in (-1, 1):
            arms[f"shift{offset:+d}"] = shifted(arms["donor"], width, len(forecasts[0][1]), offset)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, [(s, arms, width) for s in recipients]))
    def report(name):
        rows = [r[name] for r in results]
        defs = {c.revision: c.term for c in arms[name]}
        return dict(definitions=defs, summary=summarize(rows, defs), rows=rows)
    data = dict(source=source, **report("donor"),
                controls={k: report(k) for k in arms if k != "donor"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    for label, arm in (("donor", data), *data["controls"].items()):
        print(label, json.dumps(arm["summary"]))
