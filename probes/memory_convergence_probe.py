"""Can the existing sequential policy learn a computation from final outcomes?

Each run gets a fresh policy and one hidden two-input Boolean truth table.
Only the evaluator reads the table. All four inputs are equiprobable. Exact
evaluation covers the same finite domain, not generalization to unseen values.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from itertools import product
import json
from random import Random
from statistics import mean

from core.arch.sequential_decision import SequentialDecisionPolicy


INPUTS = tuple(product((0, 1), repeat=2))
KINDS = ("read.0", "read.1", "answer.0", "answer.1")
CHECKPOINTS = (16, 64, 256, 1024)


@dataclass(frozen=True)
class Setup:
    cost: float = .05
    budget: int = 3
    hidden: bool = False
    exploration: float = .15


SETUPS = {
    "normal": Setup(),
    "masked": Setup(hidden=True),
    "short": Setup(budget=2),
    "expensive": Setup(cost=.30),
    # The host still samples untried legal actions at a visited state.
    "initial_trials_only": Setup(exploration=0.),
}


def _target(table, index):
    return (table >> index) & 1


def optimum(table, setup):
    """Best achievable expected net payoff for this observation and work budget."""
    def search(indices, slots, remaining):
        if not remaining:
            return 0.
        p = mean(_target(table, i) for i in indices)
        best = max(0., max(p, 1. - p) - setup.cost)
        if setup.hidden:
            return best  # No benefit from a paid read with no visible information.
        for slot in slots:
            expected = 0.
            for bit in (0, 1):
                subset = tuple(i for i in indices if INPUTS[i][slot] == bit)
                if subset:
                    expected += len(subset) / len(indices) * search(
                        subset, slots - {slot}, remaining - 1)
            best = max(best, expected - setup.cost)
        return best

    return search(range(len(INPUTS)), {0, 1}, setup.budget)


def episode(policy, setup, inputs, *, learn=False):
    """The actor has no access to the truth table or to an unread input."""
    memory = {}
    answer = None

    def observe():
        values = tuple(-1 if setup.hidden else memory.get(i, -1) for i in (0, 1))
        actions = {f"read.{i}": (i,) for i in (0, 1) if i not in memory}
        actions.update({"answer.0": (0,), "answer.1": (1,)})
        return values, actions if answer is None else {}

    def execute(action):
        nonlocal answer
        index, = action.objects
        if action.kind.startswith("read."):
            memory[index] = inputs[index]
            return (memory[index],)
        answer = index
        return (answer,)

    trace = policy.run(observe, execute, budget=setup.budget, learn=learn)
    return trace, answer


def evaluate(policy, setup, table):
    total = hits = reads = 0
    paths = []
    for i, x in enumerate(INPUTS):
        trace, answer = episode(policy, setup, x)
        actions = tuple(step.action.kind for step in trace.steps)
        hit = int(answer == _target(table, i))
        total += hit - trace.cost
        hits += hit
        reads += sum(k.startswith("read.") for k in actions)
        paths.append(actions)
    n = len(INPUTS)
    return dict(utility=total / n, accuracy=hits / n, reads=reads / n, paths=paths)


def trial(table, seed, setup, checkpoints=CHECKPOINTS):
    rng = Random(seed + 100_000)
    policy = SequentialDecisionPolicy(("a", "b"), KINDS, cost=setup.cost,
                                      seed=seed, exploration=setup.exploration)
    records = {}
    recent = deque(maxlen=128)
    for t in range(1, max(checkpoints) + 1):
        i = rng.randrange(len(INPUTS))
        trace, answer = episode(policy, setup, INPUTS[i], learn=True)
        reward = float(answer == _target(table, i))
        recent.append(reward - trace.cost)
        policy.settle(trace, reward)
        if t in checkpoints:
            records[t] = evaluate(policy, setup, table)
            records[t]["online_utility"] = mean(recent)
    return dict(table=table, seed=seed, best=optimum(table, setup), records=records)


def summarize(rows, t):
    records = [r["records"][t] for r in rows]
    gaps = [r["best"] - rec["utility"] for r, rec in zip(rows, records, strict=True)]
    if min(gaps) < -1.e-10:
        raise AssertionError("measured payoff exceeds the achievable value")
    return dict(runs=len(rows), optimal=sum(v < 1.e-10 for v in gaps),
                gap=max(0., mean(gaps)), **{k: mean(r[k] for r in records)
                                            for k in ("utility", "accuracy", "reads", "online_utility")})


def run(arm="normal", start=7201, count=16, raw=False):
    if start < 0 or count < 1:
        raise ValueError("expected a nonnegative start and positive count")
    setup = SETUPS[arm]
    rows = [trial(table, seed, setup) for seed in range(start, start + count)
            for table in range(16)]
    end = CHECKPOINTS[-1]
    groups = {"constant": (0, 15), "single": (3, 5, 10, 12),
              "conditional": (1, 2, 4, 7, 8, 11, 13, 14), "parity": (6, 9)}
    return dict(arm=arm, setup=asdict(setup), start=start, count=count,
                checkpoints={t: summarize(rows, t) for t in CHECKPOINTS},
                final={name: summarize([r for r in rows if r["table"] in tables], end)
                       for name, tables in groups.items()},
                regressed=sum(r["records"][end]["utility"] + 1e-10 < r["records"][256]["utility"]
                              for r in rows),
                **(dict(rows=rows) if raw else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=SETUPS, default="normal")
    parser.add_argument("--start", type=int, default=7201)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--raw", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
