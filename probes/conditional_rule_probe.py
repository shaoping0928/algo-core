"""Paired held-answer evaluation of online categorical conditions."""
import argparse
from collections import Counter, defaultdict
from itertools import islice, product
import json
from pathlib import Path
from random import Random

import numpy as np

from core.arch import ConditionalRuleSearch
from probes.residual_search_probe import tree_of


def _rows(text, labels, width):
    for i in range(width, len(text)):
        yield tuple(text[i-width:i]), labels.get(text[i], 0)


def _corpus(path, seed, offset):
    with path.open(encoding="utf8") as stream:
        items = islice(stream, offset, offset + 5000)
        answers = list(dict.fromkeys(json.loads(row)["answer"] for row in items))
    answers = [x for x in answers if isinstance(x, str) and len(x) > 4]
    Random(seed).shuffle(answers)
    if len(answers) < 2800:
        raise ValueError("insufficient independent answers")
    return (answers[:1600], answers[1600:1900], answers[1900:2150],
            answers[2150:2400], answers[2400:2800])


def _adapt(prior, counts, strength):
    if not counts:
        return prior
    p = prior * strength
    for token, n in counts.items():
        p[token] += n
    return p / (strength + counts.total())


def _metrics(blocks, names, baseline=0):
    # Resample whole answers. Keep all prefixes in the same sampled answer.
    rng = np.random.default_rng(831)
    counts = np.array([len(block) for block in blocks])
    totals = np.array([np.sum(block, axis=0) for block in blocks])
    samples = rng.integers(0, len(blocks), (1000, len(blocks)))
    means = totals.sum(axis=0) / counts.sum()
    gains = totals[:, baseline, :1] - totals[:, :, 0]
    boot = gains[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None]
    return {name: dict(nll=float(nll), top1=float(top), gain=float(means[baseline, 0]-nll),
                       interval=np.quantile(boot[:, j], [.025,.975]).tolist())
            for j, (name, (nll, top)) in enumerate(zip(names, means))}


def run(path, seed=7, offset=3000, window=2048):
    train, discovery, check1, check2, test = _corpus(path, seed, offset)
    counts = Counter("".join(train))
    labels = {c: i for i, (c, _) in enumerate(counts.most_common(511), 1)}
    symbols = ["<UNK>", *labels]
    past = [row for text in train for row in _rows(text, labels, 4)]
    p0 = np.bincount([y for _, y in past], minlength=len(symbols)) + .5
    p0 /= p0.sum()
    tables = [defaultdict(Counter) for _ in range(4)]
    for x, y in past:
        for k, table in enumerate(tables, 1):
            table[x[-k:]][y] += 1

    def stream(answers):
        for text in answers:
            history = []
            for x, y in _rows(text, labels, 4):
                prior = _adapt(p0, tables[0].get(x[-1:]), 8.)
                yield x, prior, y, tree_of([history[-64:]]) if history else None
                history.append((x, y))

    discovery_rows = list(islice(stream(discovery), window))
    # Give the contiguous comparator access to the same dimensions,
    # discovery labels and strengths. Include skipping each extra order.
    discovery_p = np.array([p[y] for x, p, y, _ in discovery_rows])
    support = []
    for k in range(2, 5):
        rows = [tables[k-1].get(x[-k:], Counter()) for x, _, _, _ in discovery_rows]
        support.append(np.array([(c[y], c.total()) for c, (_, _, y, _) in
                                 zip(rows, discovery_rows)]).T)

    def objective(config):
        p = discovery_p
        for a, (hits, n) in zip(config, support):
            if a:
                p = (hits + a * p) / (n + a)
        return -np.log(p).mean()

    strengths = min(product((0, 1, 4, 16, 64), repeat=3), key=objective)
    models = {
        "single": ConditionalRuleSearch(depth=1, window=window),
        "joint": ConditionalRuleSearch(window=window, use_memory=False),
        "combined": ConditionalRuleSearch(window=window),
    }
    for model in models.values():
        model.propose(past, discovery_rows)
    for split in (check1, check2):
        used = 0
        for x, p, y, memory in islice(stream(split), window):
            for model in models.values():
                model.predict(x, p, memory=memory, learn=True)
                model.settle(y)
            used += 1
        if used != window:
            raise ValueError("validation block too short")
    names = ["bigram", "trigram", "fourgram", "tuned", *models, "without_focus", "shuffled"]
    rng = Random(seed + 513)
    memory_examples = []
    blocks, known, examples = [], [], []
    traces = Counter()
    for text in test:
        block, valid = [], []
        for x, p, y, memory in stream([text]):
            tri = _adapt(p, tables[1].get(x[-2:]), 8.)
            four = _adapt(tri, tables[2].get(x[-3:]), 8.)
            tuned = p
            for k, a in enumerate(strengths, 2):
                if a:
                    tuned = _adapt(tuned, tables[k-1].get(x[-k:]), a)
            predictions = [p, tri, four, tuned]
            trace = []
            for name, model in models.items():
                predictions.append(model.predict(x, p, memory=memory,
                                     trace=trace if name == "combined" else None))
            q = predictions[-1]
            predictions.append(models["combined"].predict(x, p, memory=memory, exclude_focus=True))
            no_focus = predictions[-1]
            # Preserve keys, counts and the marginal outcome multiset. Only
            # shuffle assignments within this already observed prefix.
            if memory is not None:
                keys, labels_seen = zip(*memory.records()[0])
                shuffled = list(labels_seen)
                rng.shuffle(shuffled)
                other = tree_of([list(zip(keys, shuffled))])
                predictions.append(models["combined"].predict(x, p, memory=other))
            else:
                predictions.append(no_focus)
            if no_focus.argmax() != q.argmax():
                effect = ("gained" if q.argmax() == y else
                          "lost" if no_focus.argmax() == y else "other")
                traces["focus_" + effect] += 1
                if (y and effect != "other"
                        and sum(e["effect"] == effect for e in memory_examples) < 4):
                    memory_examples.append(dict(
                        effect=effect, prefix="".join(x), actual=symbols[y],
                        before=symbols[no_focus.argmax()], after=symbols[q.argmax()],
                        before_p=float(no_focus[y]), after_p=float(q[y]),
                        contributions=[item for item in trace if item["expression"].startswith("focus:")]))
            metrics = [(-np.log(q[y]), float(q.argmax() == y)) for q in predictions]
            block.append(metrics)
            if y:
                valid.append(metrics)
            for item in trace:
                if item["support"]:
                    traces[item["expression"]] += 1
            if y and p.argmax() != q.argmax():
                kind = "rescued" if q.argmax() == y else "lost" if p.argmax() == y else "other"
                traces[kind] += 1
                if kind != "other" and sum(e["kind"] == kind for e in examples) < 3:
                    examples.append(dict(kind=kind, prefix="".join(x), actual=symbols[y],
                                         base=symbols[p.argmax()], selected=symbols[q.argmax()],
                                         probability=[float(p[y]), float(q[y])], trace=trace))
        blocks.append(block)
        if valid:
            known.append(valid)
    return dict(seed=seed, offset=offset, train=len(past), test=sum(map(len, blocks)),
                known=sum(map(len, known)), answers=len(test), window=window,
                rules={k: m.events for k, m in models.items()},
                all_targets=_metrics(blocks, names), known_targets=_metrics(known, names),
                vs_fourgram=_metrics(blocks, names, 2)["combined"],
                tuned_strengths=strengths,
                vs_tuned=_metrics(blocks, names, 3)["combined"],
                vs_no_focus=_metrics(blocks, names, -2)["combined"],
                vs_shuffled=_metrics(blocks, names, -1)["combined"],
                memory_examples=memory_examples,
                vs_joint=_metrics(blocks, names, 5)["combined"],
                traces=dict(traces), examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offset", type=int, default=3000)
    args = parser.parse_args()
    result = run(args.data, args.seed, args.offset)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result["all_targets"], indent=2))
