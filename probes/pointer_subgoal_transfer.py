"""Frozen-key transfer without intermediate labels, using the public learner API.

python -m probes.pointer_subgoal_transfer
"""
import argparse
from collections import Counter
from itertools import product
import json
import operator
from pathlib import Path
import pickle
from random import Random

from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from probes.pointer_intermediate_trace import OPS, _issue, _samples


ARITHMETIC = dict(add=operator.add, sub=operator.sub, mul=operator.mul, div=operator.truediv)


def _examples(seed, outer, inner):
    # Keep inputs paired across all arithmetic targets. Only the scorer and
    # factual feedback ever see the generating operations.
    if outer is not None:
        for rows, ctx, _ in _samples(seed, 1, "none", 64, 128):
            x, y, q = rows[0][1], rows[1][1], ctx[-1]
            yield rows, ctx, ARITHMETIC[outer](x, ARITHMETIC[inner](y, q))
        return
    rng = Random(seed)
    for start in range(0, 192, 8):
        batch = list(product((True, False), repeat=3))
        rng.shuffle(batch)
        for i, (x, y, q) in enumerate(batch, start):
            a, b = (seed, i, 0), (seed, i, 1)
            yield ((a, x), (b, y)), (a, b, q), x ^ y ^ q


def run(seed, enabled, operators, outer=None, inner=None, *, capacity=8, branch_composition=False,
        query_binding="offset"):
    options = DiscoveryConfig(operators=operators, recursive_subgoals=enabled,
                              branch_composition=branch_composition,
                              control=InternalControlConfig())
    model = ReferenceRuleController(max_rules=capacity, path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=options, query_binding=query_binding))
    scores = Counter(correct=0, wrong=0, abstain=0)
    proposals = 0
    first = None
    for step, (rows, ctx, target) in enumerate(_examples(seed, outer, inner), 1):
        result = _issue(model, rows, ctx, learn=step <= 64)
        if step <= 64:
            proposals += len(model.observe_result(ctx, target).proposed)
            if first is None and proposals:
                first = step
            if step == 64:
                frozen = pickle.dumps(model.rules)
        else:
            scores["abstain" if result.path is None else
                   "correct" if result.value == target else "wrong"] += 1
    if frozen != pickle.dumps(model.rules):
        raise AssertionError("test changed the model")
    return dict(seed=seed, capacity=capacity, held=dict(scores), first_entry=first, entries=proposals,
                discovery=model.rules.discovery_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-branches", action="store_true",
                        help="hold recursive discovery on and vary only branch composition")
    comparison.add_argument("--compare-bindings", action="store_true",
                            help="hold recursive discovery and branch composition on and vary query binding")
    parser.add_argument("--output", type=Path,
                        default=Path("results/recursive_subgoals/transfer.json"))
    args = parser.parse_args()
    cases = {f"{a}_{b}": dict(operators=OPS, outer=a, inner=b) for a, b in product(OPS, repeat=2)}
    cases["xor_only"] = dict(operators=("xor",))
    for size in (8, 16, 32, 64):
        name = "xor_mixed" if size == 8 else f"xor_mixed_{size}"
        cases[name] = dict(operators=("and", "or", "xor"), capacity=size)
    report = {}
    for name, config in cases.items():
        report[name] = {}
        for mode in (("offset", "record_order") if args.compare_bindings else ("off", "on")):
            recursive = args.compare_bindings or args.compare_branches or mode == "on"
            branches = args.compare_bindings or (args.compare_branches and mode == "on")
            binding = mode if args.compare_bindings else "offset"
            runs = [run(seed, recursive, branch_composition=branches, query_binding=binding, **config)
                    for seed in (7, 17, 27)]
            held = {k: sum(r["held"][k] for r in runs) for k in runs[0]["held"]}
            report[name][mode] = dict(held=held, runs=runs)
        print(name, *(row["held"] for row in report[name].values()), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
