"""Can a validated concept become an operand for a later pointer rule?

python -m probes.feature_relay_probe --out results/feature_relay.json
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from random import Random

from core.arch import FeaturePoint, PointerSearchConfig, ReferenceRuleController
from core.arch.feature_relay import RelayPolicy
from probes.pointer_search_probe import mount


@dataclass(frozen=True)
class Case:
    query: int
    answer: int
    rows: tuple
    order: tuple


def example(rng, permutation, transfer):
    # Only the generator knows the latent relation. Fresh translations prevent
    # matching raw coordinates. Distractors share each individual difference.
    def point(dx, dy, bias):
        x, y = rng.sample(range(100_000, 10_000_000), 2)
        values = (x + dx, x, y + dy, y, bias)
        return FeaturePoint(tuple(values[i] for i in permutation))

    a, b, c, d = rng.sample(range(10, 100), 4)
    while a*b == c*d:
        a, b, c, d = rng.sample(range(10, 100), 4)
    k, l, m, n = rng.sample(range(30_000, 80_000), 4)
    if transfer:
        left, right = (a, b), (c, d)
        l = k + a*b - c*d
    else:
        left, right = (a*b, c*d), (a*c, b*d)
    query, answer, first, second = rng.sample(range(1 << 50), 4)
    rows = ((query, point(*left, k)), (point(*right, l), answer),
            (point(left[0], left[1]+1, m), first), (point(left[0]+1, left[1], n), second))
    return Case(query, answer, rows, tuple(rng.sample(range(4), 4)))


def controller(width=5, depth=2, *, terms=8192, beam=0):
    return ReferenceRuleController(max_rules=32, path_search=PointerSearchConfig(
        relay_width=width, relay_depth=depth, relay_terms=terms, relay_beam=beam))


def train(model, cases, *, block_reuse=False):
    history = []
    for case in cases:
        mount(model, case.rows, case.order)
        if block_reuse:
            # Existing rules retain their nodes and votes. Remove only the
            # ability to use their roots as operands during the next search.
            model.rules.concepts.roots = []
        result = model.forecast([case.query], learn=True)
        added = model.observe_result([case.query], case.answer)
        history.append(dict(predicted=result.value, actual=case.answer,
                            proposed=len(added.proposed), verified=len(model.rules.concepts.roots),
                            search=model.rules.relay_policy.trace))
    return history


def describe(graph, key):
    node = graph.nodes[key]
    if node["op"] == "input":
        return "x" + str(node["value"])
    return node["op"] + "(" + ",".join(describe(graph, k) for k in node["children"]) + ")"


def audit(model, case, prediction, previous):
    graph = model.rules.concepts
    root = prediction.path.link.root
    dependencies = [key for key, _ in graph.snapshot([root])["nodes"]
                    if key != root and key in previous]
    points = [case.rows[0][1]] + [row[0] for row in case.rows[1:]]
    cache = graph.evaluate([p.values for p in points])
    return dict(root=root, expression=describe(graph, root), reused=dependencies,
                columns={key: cache[key].tolist() for key in [*dependencies, root]},
                points=[p.values for p in points], query=case.query,
                candidates=[row[1] for row in case.rows[1:]], order=case.order,
                prediction=asdict(prediction))


def evaluate(model, cases, previous=()):
    scores = Counter(correct=0, wrong=0, abstain=0, reused=0)
    trace = None
    for case in cases:
        mount(model, case.rows, case.order)
        result = model.forecast([case.query])
        if result.value is None:
            scores["abstain"] += 1
        elif result.value != case.answer:
            scores["wrong"] += 1
        else:
            scores["correct"] += 1
            if trace is None:
                trace = audit(model, case, result, previous)
            root = result.path.link.root
            if any(key in previous and key != root
                   for key, _ in model.rules.concepts.snapshot([root])["nodes"]):
                scores["reused"] += 1
    return dict(scores=scores, trace=trace)


def interventions(model, cases, coordinate):
    counts = Counter()
    for case in cases:
        start, (target, answer), (other, alternative), last = case.rows
        values = list(target.values)
        values[coordinate] += 1
        for name, row, second, expected in (
            ("swap", other, target, alternative),
            ("collision", target, target, None),
            ("perturb", FeaturePoint(values), other, None),
        ):
            mount(model, (start, (row, answer), (second, alternative), last), case.order)
            counts[name] += int(model.predict([case.query]) == expected)
    return counts


def run(seed, count):
    rng = Random(seed)
    perm = rng.sample(range(5), 5)
    def batch(transfer, size):
        return [example(rng, perm, transfer) for _ in range(size)]
    first, second = batch(False, 6), batch(True, 6)
    test_a, test_b = batch(False, count), batch(True, count)
    report = dict(seed=seed, permutation=perm, count=count)
    for name, model in (("raw", controller(0)), ("one_layer", controller(depth=1)),
                        ("no_reuse", controller()), ("recursive", controller())):
        a = train(model, first)
        prior = set(model.rules.concepts.roots)
        before = evaluate(model, test_a)
        b = train(model, second, block_reuse=name == "no_reuse")
        report[name] = dict(train_a=a, train_b=b, first=before,
                            transfer=evaluate(model, test_b, prior),
                            retention=evaluate(model, test_a)["scores"])
        if name == "recursive":
            report[name]["checks"] = interventions(model, test_b, perm.index(4))
    return report


def bounded(seed, count=32):
    rng = Random(seed)
    perm = rng.sample(range(5), 5)
    first, second = [[example(rng, perm, t) for _ in range(6)] for t in (False, True)]
    tests = [[example(rng, perm, t) for _ in range(count)] for t in (False, True)]
    report = dict(seed=seed, count=count, permutation=perm)
    paired = Counter()
    for name in ("enumerate", "random", "guided", "no_credit"):
        model = controller(terms=400, beam=0 if name == "enumerate" else 8)
        if name == "guided":
            # Replay the same choice with the same DAG and candidates. This
            # shadow comparison cannot change the search or receive credit.
            select = model.rules.relay_policy.select
            def instrumented(*args):
                chosen = select(*args)
                shadow = RelayPolicy().select(*args)
                paired["decisions"] += 1
                paired["different_set"] += int(chosen.keys() != shadow.keys())
                return chosen
            model.rules.relay_policy.select = instrumented
        if name == "no_credit":
            model.rules.relay_policy.observe = lambda *args: None
        if name == "random":
            draw = Random(seed)
            def random_front(graph, operands, additions, pair, width, remaining):
                keys = draw.sample(list(additions), min(width, len(additions)))
                return {key: additions[key] for key in keys}
            model.rules.relay_policy.select = random_front
        logs = []
        for cases in (first, second):
            history = train(model, cases)
            logs.append(history)
            if cases is first:
                prior = set(model.rules.concepts.roots)
        report[name] = dict(first=evaluate(model, tests[0])["scores"],
                            transfer=evaluate(model, tests[1], prior)["scores"],
                            training=logs)
    report["paired"] = paired
    return report


def compare_search(rows):
    counts = sum((row["paired"] for row in rows), Counter())
    for row in rows:
        for a, b in zip(row["guided"]["training"], row["no_credit"]["training"]):
            for left, right in zip(a, b):
                if left["search"] and right["search"]:
                    counts["both_expanded"] += 1
                    x, y = ({s["root"] for s in step["search"][0]["chosen"]}
                            for step in (left, right))
                    counts["different_frontier"] += int(x != y)
                    counts["different_proposal_count"] += int(left["proposed"] != right["proposed"])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/feature_relay.json"))
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    results = [run(seed, args.count) for seed in (7, 17, 27)]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    budget = [bounded(seed) for seed in range(101, 121)]
    changes = compare_search(budget)
    print(changes)
    args.out.write_text(json.dumps(dict(reuse=results, bounded=budget, changes=changes),
                                    indent=2), encoding="utf-8")
    for name in ("enumerate", "random", "guided", "no_credit"):
        for phase in ("first", "transfer"):
            print(name, phase, sum((r[name][phase] for r in budget), Counter()))
    for row in results:
        for name in ("raw", "one_layer", "no_reuse", "recursive"):
            item = row[name]
            print(row["seed"], name, item["first"]["scores"]["correct"],
                  item["transfer"]["scores"], item["retention"]["correct"], item.get("checks", ""))
