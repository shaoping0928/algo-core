"""Train on anonymous links, freeze, and change every symbol and record order.

python -m probes.pointer_search_probe --out results/pointer_search.json
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random

from core.arch import PointerSearchConfig, ReferenceRuleController


def example(rng, offsets, branch=False, shortcut=False):
    # Disjoint identifiers across roles. Their magnitudes and order are random.
    pool = iter(rng.sample(range(1 << 50), 128))
    values = [next(pool) for _ in range(len(offsets) + 1)]
    rows = []
    key, extra = next(pool), next(pool)
    for i, delta in enumerate(offsets):
        row = [values[i], *(next(pool) for _ in range(abs(delta)-1)), values[i+1]]
        if branch and not i:
            row[1] = key
        rows.append(tuple(row if delta > 0 else reversed(row)))
    if branch:
        # Neither the query key nor the starting symbol alone selects a row.
        rows.extend([(values[0], next(pool), next(pool)), (next(pool), key, next(pool))])
    for _ in range(6):
        rows.append(tuple(next(pool) for _ in range(rng.randint(2, 4))))
    # A spurious single-hop explanation of the discovery example.
    rows.append((extra, values[-1] if shortcut else next(pool)))
    return (values[0], key, extra), rows, values


def mount(model, rows, order):
    model.begin_episode()
    leaves = [model.remember_leaf(rows[i]) for i in order]
    groups = [model.group(leaves[i::2]) for i in range(2)]
    model.focus(model.group(groups))


def run(seed, depth, count, branch=False):
    rng = Random(seed + depth * 1000)
    offsets = [rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(depth)]
    if branch:
        offsets[0] = 2
    model = ReferenceRuleController(path_search=PointerSearchConfig())
    single = ReferenceRuleController()
    log = []
    for step in range(8):
        context, rows, values = example(rng, offsets, branch, shortcut=step == 0)
        order = rng.sample(range(len(rows)), len(rows))
        for host in (model, single):
            mount(host, rows, order)
        prediction, rule = single.select(context)
        single.observe_result(context, values[-1], prediction=prediction, rule=rule)
        result = model.forecast(context, learn=True)
        added = model.observe_result(context, values[-1])
        log.append(dict(step=step, proposed=[asdict(p) for p in added.proposed],
                        used=result.path is not None, correct=result.value == values[-1]))
    verified = [asdict(path) for path in model.rules.evidence if model.rules.verified(path)]
    wins = single_wins = bad = broken = ambiguous = misleading = 0
    trace = None
    for _ in range(count):
        context, rows, values = example(rng, offsets, branch)
        order = rng.sample(range(len(rows)), len(rows))
        for host in (single, model):
            mount(host, rows, order)
        single_wins += int(single.predict(context) == values[-1])
        result = model.forecast(context)
        wins += int(result.value == values[-1])
        bad += int(result.value is not None and result.value != values[-1])
        if trace is None:
            trace = dict(query=context, actual=values[-1], prediction=asdict(result),
                         records=[model.tree.graph.get(h.record).value["sequence"]
                                  for h in result.trace])
        # Break a shared intermediate value. The correct content remains
        # present in the focus, but the path to it has disappeared.
        missing, false_end, other = rng.sample(range(1 << 50), 3)
        changed = list(rows)
        changed[1] = tuple(missing if v == values[1] else v for v in rows[1])
        mount(model, changed, order)
        broken += int(model.predict(context) is not None)
        # Conflicting destinations for the same visible conditions.
        rival = tuple(false_end if v == values[-1] else v for v in rows[depth-1])
        mount(model, [*rows, rival], [*order, len(rows)])
        ambiguous += int(model.predict(context) is not None)
        # Only the wrong path survives. Keep the true value elsewhere in
        # the tree without a usable link from the visible query.
        wrong_only = list(rows)
        wrong_only[depth-1] = rival
        wrong_only.append((other, values[-1]))
        mount(model, wrong_only, [*order, len(rows)])
        predicted = model.predict(context)
        misleading += int(predicted is not None and predicted != values[-1])
    return dict(seed=seed, depth=depth, branch=branch, offsets=offsets, count=count,
                single=single_wins, hits=wins, wrong=bad, broken_emits=broken,
                ambiguous_emits=ambiguous, wrong_only_errors=misleading,
                learning=log, verified=verified, trace=trace)


def mixed(seed, count, *, specialize=True):
    """One learner must stop at different depths using a shared query feature."""
    rng = Random(seed)
    config = PointerSearchConfig(max_specializations=4 if specialize else 0)
    model = ReferenceRuleController(path_search=config, max_rules=16)
    sequence = [2,3,4] * 8
    rng.shuffle(sequence)
    totals = {i: dict(hits=0, wrong=0, abstain=0) for i in (2,3,4)}
    for i, depth in enumerate(sequence + [2,3,4] * count):
        pool = iter(rng.sample(range(1 << 50), 64))
        values = [next(pool) for _ in range(5)]
        markers = [next(pool) for _ in range(4)]
        rows = []
        for j, marker in enumerate(markers):
            rows.append((values[j], values[j+1], marker))
            # Matching the marker alone leaves two different answers.
            rows.append((next(pool), next(pool), marker))
        mount(model, rows, rng.sample(range(len(rows)), len(rows)))
        context = (values[0], markers[depth-1])
        if i < len(sequence):
            model.forecast(context, learn=True)
            model.observe_result(context, values[depth])
        else:
            result = model.predict(context)
            outcome = "abstain" if result is None else "hits" if result == values[depth] else "wrong"
            totals[depth][outcome] += 1
    return dict(seed=seed, specialize=specialize, totals=totals,
                verified=[asdict(p) for p in model.rules.evidence if model.rules.verified(p)])


def collisions(seed, count, width):
    """Keep the chain intact and vary how often unrelated links share an anchor."""
    rng = Random(seed)
    model = ReferenceRuleController(path_search=PointerSearchConfig(resolve_width=width))
    for _ in range(8):
        a, b, c, d = rng.sample(range(1000, 100000), 4)
        mount(model, [(a, b), (b, c), (c, d)], rng.sample(range(3), 3))
        model.forecast([a], learn=True)
        model.observe_result([a], d)
    totals = {}
    for size in (256, 32, 8):
        counts = dict(hits=0, wrong=0, abstain=0)
        for _ in range(count):
            a, b, c, d = rng.sample(range(size), 4)
            noise = [tuple(rng.sample(range(size), 2)) for _ in range(6)]
            rows = [(a, b), (b, c), (c, d), *noise]
            mount(model, rows, rng.sample(range(len(rows)), len(rows)))
            value = model.predict([a])
            counts["abstain" if value is None else "hits" if value == d else "wrong"] += 1
        totals[size] = counts
    return dict(seed=seed, width=width, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = []
    for depth, branch in ((2, False), (3, False), (4, False), (3, True)):
        for seed in args.seeds:
            row = run(seed, depth, args.count, branch)
            results.append(row)
            print(seed, row["offsets"], "branch" if branch else "plain",
                  {k: row[k] for k in ("single", "hits", "wrong", "broken_emits",
                                        "ambiguous_emits", "wrong_only_errors")})
    controls = []
    for seed in args.seeds:
        for specialize in (False, True):
            row = mixed(seed, args.count, specialize=specialize)
            print(seed, "mixed", specialize, row["totals"])
            controls.append(row)
    noise = [collisions(seed, args.count, width) for seed in args.seeds for width in (1, 16)]
    for row in noise:
        print(row["seed"], "collisions", row["width"], row["totals"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(fixed=results, mixed=controls, noise=noise), indent=2),
                            encoding="utf-8")
