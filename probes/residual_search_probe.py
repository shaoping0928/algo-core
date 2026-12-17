"""Frozen cross-experience tests for the same online rule learner."""
import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
import random

import numpy as np
from statistics import mean

from core.arch import ReferenceTreeMemory, ResidualRuleSearch
from core.arch.toy import PointMassGoal


def tree_of(records):
    tree = ReferenceTreeMemory()
    ids = [tree.remember_leaf(row) for row in records]
    tree.focus(tree.group(ids))
    return tree


def trajectory(seed):
    rng = random.Random(seed)
    for episode in range(100):
        env = PointMassGoal(seed * 1000 + episode)
        current = previous = float(env.reset()[0])
        done = False
        while not done:
            action = rng.choice(env.action_space)
            obs, _, done = env.step(action)
            actual = float(obs[0])
            yield (current, previous, float(action)), current, None, actual
            previous, current = current, actual


def association(seed):
    rng = random.Random(seed)
    while True:
        a, b, c, d, e, f = (str(i) for i in rng.sample(range(10**9), 6))
        records = [(a, b), (b, c), (d, e), (e, f)]
        rng.shuffle(records)
        yield (a, d), b, tree_of(records), c


def logic(seed, *, noise=False):
    rng = random.Random(seed)
    while True:
        a, b, c, d = [bool(rng.getrandbits(1)) for _ in range(4)]
        y = bool(rng.getrandbits(1)) if noise else (a ^ b) and c
        yield (a, b, c, d), False, None, y


def text_rows(path, seed):
    # Independent whole answers. Fit the local baseline on a separate prefix.
    with path.open(encoding="utf8") as f:
        answers = list(dict.fromkeys(json.loads(row)["answer"]
                                     for row in islice(f, 3000)))
    random.Random(seed).shuffle(answers)
    counts = defaultdict(Counter)
    total = Counter()
    for text in answers[:1000]:
        total.update(text)
        for x, y in zip(text, text[1:]):
            counts[x][y] += 1
    default = total.most_common(1)[0][0]
    preds = {x: row.most_common(1)[0][0] for x, row in counts.items()}

    def stream(split):
        for text in split:
            for pos in range(3, len(text)):
                prefix = text[max(0, pos-64):pos]
                yield tuple(prefix[-3:]), preds.get(prefix[-1], default), tree_of([prefix]), text[pos]
    return stream(answers[1000:1800]), stream(answers[1800:])


def score(train, held, n, m):
    learner = ResidualRuleSearch()
    for x, base, tree, y in islice(train, n):
        learner.predict(x, base, memory=tree, learn=True)
        learner.settle(y)
    before = learner.clock
    base_losses, losses = [], []
    changed = better = worse = 0
    for x, base, tree, y in islice(held, m):
        guess = learner.predict(x, base, memory=tree)
        a, b = learner.loss(base, y), learner.loss(guess, y)
        base_losses.append(a)
        losses.append(b)
        changed += int(guess != base)
        better += int(b < a)
        worse += int(b > a)
    if before != n or len(losses) != m or learner.clock != before:
        raise RuntimeError("incomplete or mutable evaluation")
    events = list(learner.events)
    return learner, dict(baseline=mean(base_losses), learned=mean(losses),
                         changed=changed, better=better, worse=worse,
                         active=learner.active(), events=events,
                         feedback=learner.feedback_count)


def control(learner, seed, linear):
    # Use only predicted position to choose an action. Identical ties in both arms.
    def rollout(model):
        returns = []
        for episode in range(48):
            env = PointMassGoal(seed * 1000 + episode)
            p = prev = float(env.reset()[0])
            done = False
            total = 0.
            while not done:
                def cost(a):
                    if model == "linear":
                        value = np.dot(linear, [p, prev, a, 1.])
                    elif model == "learned":
                        value = learner.predict((p, prev, float(a)), p)
                    else:
                        value = p
                    return abs(value)
                action = min((1, 0, 2), key=cost)
                obs, signal, done = env.step(action)
                total += signal.dopamine - signal.pain
                prev, p = p, float(obs[0])
            returns.append(total)
        return mean(returns)
    return [rollout("baseline"), rollout("learned"), rollout("linear")]


def run(seed, data=None, n=192, m=384):
    rows = {}
    for name, make in (("point_mass", trajectory), ("association", association),
                       ("logic", logic), ("noise", lambda s: logic(s, noise=True))):
        learner, row = score(make(seed), make(seed + 100), n, m)
        if name == "point_mass":
            # Same examples and visible coordinates, no privileged velocity.
            samples = list(islice(trajectory(seed), n))
            linear = np.linalg.lstsq([(*x, 1.) for x, _, _, _ in samples],
                                     [y for _, _, _, y in samples], rcond=None)[0]
            row["linear"] = mean((np.dot(linear, [*x, 1.]) - y)**2
                                 for x, _, _, y in islice(trajectory(seed + 100), m))
            row["return"] = control(learner, seed + 200, linear)
        rows[name] = row
    if data is not None:
        _, rows["text"] = score(*text_rows(data, seed), n, m)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--test", type=int, default=384)
    args = parser.parse_args()
    rows = run(args.seed, args.data, args.train, args.test)
    for name, row in rows.items():
        print(name, row["baseline"], row["learned"], row.get("return"),
              row["changed"], row["active"][:4])
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf8")
