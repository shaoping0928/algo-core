"""Single-threaded audit of the mixed-operator runs in pointer_subgoal_transfer.

python -m probes.pointer_boolean_trace

Only the real settled forecast reaches the learner. Waiting-list answers,
the continuation of one stopped search and truth-table scores are audit-only.
"""
from collections import Counter
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from core.arch import (DiscoveryConfig, InternalControlConfig, PointerFormula,
                       PointerSearchConfig, ReferenceRuleController)
from core.arch import derived_pointer as dp, pointer_search as ps
from core.arch.rule_demand import DiscoveryDemand
from probes.pointer_intermediate_trace import _issue, _measure
from probes.pointer_subgoal_transfer import _examples


def _name(path):
    if path == -1:
        return "q"
    if path.offsets != (1,) or path.guards or path.link:
        raise ValueError(f"unexpected path in one-hop experiment: {path}")
    left = {-3: "x", -2: "y"}[path.query_offset]
    f = path.formula
    if f is None:
        return left
    if f.primary is not None:
        left = f"({_name(f.primary)})"
    op = {"and": "∧", "or": "∨", "xor": "⊕"}[f.op]
    right = _name(f.operand)
    return left + op + (f"({right})" if len(right) > 1 else right)


def _table(cfg, paths):
    """Use the actual resolver on a separate copy of each possible input."""
    hits = Counter()
    for rows, ctx, target in islice(_examples(0, None, None), 8):
        probe = ReferenceRuleController(path_search=cfg)
        _issue(probe, rows, ctx, learn=True)
        view = probe.rules.pending[0]
        for path in paths:
            trial = view.resolve(path)
            hits[_name(path)] += int(trial is not None and trial.value is target)
    return dict(sorted(hits.items()))


def _continue(view, cfg, state, target, remaining, log):
    """Try the first child for each distinct unmet inverse on the frozen case."""
    opt = cfg.discovery
    reads = list(ps._operands(view, cfg))
    supported = list(state.formula_operands(view, opt))
    visible = {t["value"] for t in log["choices"]}
    edges = {}
    # This step finished its entire root sweep, with no operator rotation.
    branches = ((t, op) for t in reads if type(t.value) is bool for op in opt.operators)
    for (t, op), lookup in zip(branches, log["lookups"], strict=True):
        if (op, t.value, target) != (lookup["op"], lookup["primary"], lookup["target"]):
            raise AssertionError("root sweep changed")
        need = lookup["need"]
        if need and len(need) == 1 and need[0] != target and need[0] not in visible:
            edges.setdefault(need[0], []).append((t.path, op))
    work = Counter()
    results, paths = [], set()
    for wanted, parents in edges.items():
        demand = DiscoveryDemand("next", None, wanted, 1)
        child = next(dp.derive(view, demand, reads, supported, opt.operators,
                               remaining - work["derive_work"], opt.depth - 1,
                               recursive_subgoals=True, stats=work), None)
        if child is None:
            continue
        for primary, op in parents:
            if work["derive_work"] >= remaining:
                break
            work["derive_work"] += 1
            work["joins"] += 1
            parent = replace(primary, formula=PointerFormula(op, child))
            paths.update((child, parent))
            results.append(dict(need=wanted, child=_name(child), parent=_name(parent),
                                value=view.resolve(parent).value))
    return dict(remaining=remaining, work=dict(work), results=results, table_hits=_table(cfg, paths))


def run(seed, enabled=True, capacity=8):
    options = DiscoveryConfig(operators=("and", "or", "xor"), recursive_subgoals=enabled,
                              control=InternalControlConfig())
    cfg = PointerSearchConfig(max_hops=1, evaluation="incremental", discovery=options)
    model, plain = (ReferenceRuleController(max_rules=capacity, path_search=cfg) for _ in range(2))
    rules = model.rules
    steps, paths = [], set()
    held = Counter(correct=0, wrong=0, abstain=0)
    for i, (rows, ctx, actual) in enumerate(_examples(seed, None, None), 1):
        trace = {}
        result = _issue(model, rows, ctx, learn=i <= 64, trace=trace)
        if i > 64:
            held["abstain" if result.path is None else
                 "correct" if result.value is actual else "wrong"] += 1
            continue
        view, _, _, trials = rules.pending
        state = rules.discovery_state
        old = tuple(rules.evidence)
        shadow = {_name(p): t.value for p in state.waiting if (t := view.resolve(p)) is not None}
        log = dict(reads=[], choices=[], lookups=[], joins=[], generated=[])
        inspect_stop = (seed, i, enabled, capacity) == (27, 3, True, 8)
        measure = _measure(cfg, "recursive", log) if inspect_stop else dp.derive
        emitted = []

        def capture(*args, **kwargs):
            for path in measure(*args, **kwargs):
                emitted.append(path)
                yield path

        with patch.object(ps, "derive", capture):
            model.observe_result(ctx, actual)
        paths.update(emitted)
        paths.update(view.proposals)
        delta = rules.discovery_state.stats - state.stats
        review = rules.usage_review()
        pool = {}
        for p, s in rules.evidence.items():
            use = review.get((p, None))
            pool[_name(p)] = dict(hits=s.hits, misses=s.misses, improvement=s.improvement,
                                  verified=rules.verified(p), usage=asdict(use) if use else None)
        scores = {}
        if len(old) + len(view.recalled) + len(view.proposals) > capacity:
            scores = state.stage().potential(view.proposals, view, options)
        row = dict(step=i, inputs=[rows[0][1], rows[1][1], ctx[-1]], actual=actual,
                   issued=_name(result.path) if result.path else None, prediction=result.value,
                   reason=result.reason, votes={_name(t.path): t.value for t in trace["votes"]},
                   trials={_name(p): v for p, v in trials.items()}, shadow_waiting=shadow,
                   known={_name(t.path): t.value for t in view.known},
                   recalled=list(map(_name, view.recalled)), generated=list(map(_name, emitted)),
                   proposed=list(map(_name, view.proposals)), replay={_name(p): v[0] for p, v in scores.items()},
                   removed=[_name(p) for p in old if p not in rules.evidence], pool=pool,
                   waiting=list(map(_name, rules.discovery_state.waiting)), stats=dict(delta),
                   actions=[e.action for e in rules.internal_control.last],
                   credits=[asdict(e) for e in rules.internal_control.credits])
        if inspect_stop:
            row["lookups"] = log["lookups"]
            row["shadow_continuation"] = _continue(
                view, cfg, state.stage(), actual, options.combinations - delta["derive_work"], log)
        steps.append(row)
        other = _issue(plain, rows, ctx, learn=True)
        plain.observe_result(ctx, actual)
        if result != other or pickle.dumps(rules) != pickle.dumps(plain.rules):
            raise AssertionError(f"instrumentation changed learning at {seed}/{i}")
        if i == 64:
            frozen = pickle.dumps(rules)
    if frozen != pickle.dumps(rules):
        raise AssertionError("evaluation changed the model")
    return dict(seed=seed, enabled=enabled, capacity=capacity, held=dict(held),
                stats=rules.discovery_stats, table_hits=_table(cfg, paths), steps=steps)


if __name__ == "__main__":
    runs = [run(seed) for seed in (7, 17, 27)] + [run(27, False), run(27, capacity=32)]
    output = Path("results/recursive_subgoals/boolean_trace.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    for case in runs:
        print(case["seed"], case["enabled"], case["capacity"], case["held"])
