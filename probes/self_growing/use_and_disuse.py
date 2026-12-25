"""Measure a previously discovered program across steps, paths and changing streams.

Only the probe specifies the comparison horizon, the observation schedule and
the evidence update. Nothing here modifies the interpreter or its callers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from math import fsum, isclose, isfinite, isqrt
from random import Random
from statistics import mean

from core.self_growing.tape import Tape, execute, instruction as ins
from .code_growth import DATA, INITIAL, OUT, discover, feedback, issue, stream


@lru_cache(maxsize=1)
def acquired():
    """Recover the definition from old experience, without carrying its last state."""
    _, record = discover(list(stream(13, 24, "inputs")))
    code = record["code"]
    if len(code) != 3 or code[0] != INITIAL.word(0):
        raise RuntimeError("expected a two-word extension to the original prediction")
    return Tape.assemble(DATA, code), record["cost"]


def facts(bits, linked):
    """Each episode starts in addition. Only the environment sees linked."""
    sign = 1
    for bit in (*bits, 0):
        a = -1 if bit else 1
        yield (a, 1), a + sign
        if linked and bit:
            sign = -sign


@dataclass(frozen=True)
class Result:
    error: float
    work: int
    writes: int

    def loss(self, price):
        return self.error + price * self.work


def predict(image, x):
    step = issue(image, x, trace=False)
    if step.status != "end":
        raise RuntimeError("invalid forecast")
    return step


def update(image, y):
    step = feedback(image, y, trace=False)
    if step.status != "end":
        raise RuntimeError("invalid update")
    return step


def rollout(program, rows, *, updates=None):
    """Use a prefix of feedback calls. Retain the last code even after stopping."""
    error = work = writes = 0
    for i, (inputs, actual) in enumerate(rows):
        p = predict(program, inputs)
        work += p.cost
        error += abs(p.image.cells[OUT] - actual)
        program = p.image
        if i + 1 < len(rows) and (updates is None or i < updates):
            u = update(p.image, actual)
            work += u.cost
            writes += p.image.word(0) != u.image.word(0)
            program = u.image
    return Result(error, work, writes)


def single_edits(program, rows, price):
    """Independently insert one update at each possible baseline occurrence.

    The prefix is frozen and shared for each comparison. The next forecast
    is issued from the changed state, then that private state is discarded.
    """
    gain = work = 0
    for (x, y), (next_x, next_y) in zip(rows, rows[1:]):
        before = predict(program, x)
        alt = update(before.image, y)
        a = predict(before.image, next_x)
        b = predict(alt.image, next_x)
        gain += abs(a.image.cells[OUT] - next_y) - abs(b.image.cells[OUT] - next_y)
        gain -= price * (alt.cost + b.cost - a.cost)
        work += before.cost + alt.cost + a.cost + b.cost
    return gain, work


def prefix_gains(program, rows, price):
    """Offline comparisons with identical prefixes and a common continuation.

    In both branches keep the resulting opcode until the episode ends. The
    incremental gains thus compare successive fully specified programs.
    """
    plans = [rollout(program, rows, updates=j) for j in range(len(rows))]
    losses = [r.loss(price) for r in plans]
    return tuple(a - b for a, b in zip(losses, losses[1:])), sum(r.work for r in plans)


def exact(program, horizon, price):
    """Exhaustive evaluator on a finite input set, never training support."""
    choices = dict(base=INITIAL,
                   first=Tape.assemble(DATA, [program.word(0), program.word(1)]),
                   second=Tape.assemble(DATA, [program.word(0), program.word(2)]),
                   both=program)
    result = {}
    for linked in (True, False):
        scores = {name: [] for name in choices}
        singles = []
        prefixes = []
        diagnostic = 0
        for bits in product((0, 1), repeat=horizon - 1):
            rows = tuple(facts(bits, linked))
            for name, image in choices.items():
                score = rollout(image, rows)
                scores[name].append(score)
                diagnostic += score.work
            gain, work = single_edits(program, rows, price)
            diagnostic += work
            singles.append(gain)
            increments, work = prefix_gains(program, rows, price)
            diagnostic += work
            prefixes.append(increments)
            overall = scores["base"][-1].loss(price) - scores["both"][-1].loss(price)
            if not isclose(fsum(increments), overall, abs_tol=1e-10):
                raise AssertionError("prefix accounting is inconsistent with full deployment")
        base = mean(r.loss(price) for r in scores["base"])
        result["linked" if linked else "stable"] = dict(
            episodes=len(singles), single_gain=mean(singles), diagnostic_work=diagnostic,
            prefix_gains=[mean(column) for column in zip(*prefixes, strict=True)],
            paths={k: dict(error=mean(r.error for r in group), work=mean(r.work for r in group),
                           writes=mean(r.writes for r in group),
                           gain=base - mean(r.loss(price) for r in group))
                   for k, group in scores.items()})
    return result


# One replaceable experiment program. A comparison is only supplied when
# both complete paths were observed. Lack of an opportunity never writes zero.
SCORE, ZERO, CHOOSE, FACTOR, DELTA = range(2, 7)


def selector(factor):
    return Tape.assemble([0, 0, 0, factor, 0], [
        ins("gt", CHOOSE, SCORE, ZERO),
        ins("mul", SCORE, SCORE, FACTOR),
        ins("add", SCORE, SCORE, DELTA),
    ])


def episode(memory, program, rows, *, compare, price):
    """Choose before seeing the episode. Charge both paths on measured trials."""
    pick = execute(memory, limit=1, end=1, trace=False)
    if pick.status != "end":
        raise RuntimeError("invalid choice")
    chosen = bool(pick.image.cells[CHOOSE])
    base = rollout(INITIAL, rows) if compare or not chosen else None
    active = rollout(program, rows) if compare or chosen else None
    live, other = (active, base) if chosen else (base, active)
    spent = live.work + pick.cost
    after, gain = pick.image, None
    if compare:
        gain = base.loss(price) - active.loss(price)
        settled = execute(after, limit=2, start=1, inputs={DELTA: gain}, trace=False)
        if settled.status != "end":
            raise RuntimeError("invalid evidence update")
        spent += settled.cost + other.work
        after = settled.image
    return after, dict(chosen=chosen, gain=gain, prior=memory.cells[SCORE],
                       score=after.cells[SCORE], error=live.error, work=spent,
                       loss=live.error + price * spent)


def simulate(program, seed, horizon, span, price, *, factor, schedule, raw=False):
    """Carry a single evidence state through all three unannounced phases."""
    rng = Random(seed)
    memory = selector(factor)
    phases = {}
    number = 0
    for name, linked in (("start", True), ("stable", False), ("return", True)):
        events = []
        for _ in range(span):
            bits = tuple(rng.randrange(2) for _ in range(horizon - 1))
            number += 1
            compare = (schedule == "all" or (schedule == "square" and isqrt(number)**2 == number)
                       or (schedule == "early" and number <= isqrt(3 * span)))
            memory, event = episode(memory, program, tuple(facts(bits, linked)),
                                    compare=compare, price=price)
            events.append(event)
        phases[name] = dict(
            active=sum(e["chosen"] for e in events),
            compared=sum(e["gain"] is not None for e in events),
            mae=mean(e["error"] for e in events) / horizon,
            work=mean(e["work"] for e in events), loss=mean(e["loss"] for e in events),
            **(dict(events=events) if raw else {}))
    return phases


def run(*, start=101, count=16, horizon=12, span=64, price=.05, raw=False):
    if (type(start) is not int or start < 0
            or any(type(v) is not int or v < 1 for v in (count, span, horizon))
            or not 2 <= horizon <= 14 or not isfinite(price) or price < 0):
        raise ValueError("expected positive sizes, horizon 2..14 and a finite nonnegative price")
    image, discovery_cost = acquired()
    modes = dict(all_history=("all", 1.), recent=("all", .75),
                 early=("early", .75), square=("square", .75))
    report = {}
    for mode, (schedule, factor) in modes.items():
        trials = [simulate(image, seed, horizon, span, price,
                           factor=factor, schedule=schedule, raw=raw)
                  for seed in range(start, start + count)]
        averages = {phase: {key: mean(t[phase][key] for t in trials)
                            for key in ("active", "compared", "mae", "work", "loss")}
                    for phase in trials[0]}
        report[mode] = dict(phases=averages, loss=mean(p["loss"] for p in averages.values()),
                            **(dict(trials=trials) if raw else {}))
    return dict(start=start, count=count, horizon=horizon, span=span, price=price,
                code=[image.word(i) for i in range(image.size)], prior_search_work=discovery_cost,
                exact=exact(image, horizon, price), online=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field, default in (("start", 101), ("count", 16), ("horizon", 12), ("span", 64)):
        parser.add_argument("--" + field, type=int, default=default)
    parser.add_argument("--price", type=float, default=.05)
    parser.add_argument("--raw", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
