"""Probe whether executed COPY paths can suggest a useful next instruction.

The search gets settled observations and final values only.
A fixed grammar allows a direct read and up to three
prefixes, each rewriting one existing source address. No control flow here.
"""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from random import Random

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime
from core.self_growing.tape import WIDTH, Tape, execute, instruction


PREFIX, SHADOW, TEST = 32, 16, 96
MAX_WORDS = 4
MODES = ("blind", "path", "support", "shuffled", "guided", "no_drop", "strict")


def stream(seed, depth, *, width=4, distinct=False, offset=0, decoys=0):
    """Randomize all port locations. Do not expose the level assignment to search."""
    if not 1 <= depth <= 3:
        raise ValueError("expected one to three dereferences")
    rng = Random(seed)
    slots = list(range(2, 3 + 3 * width + decoys))
    rng.shuffle(slots)
    end = 1 + 3 * width
    root, rest, distractors = slots[0], slots[1:end], slots[end:]
    levels = [rest[i:i + width] for i in range(0, len(rest), width)]
    for _ in range(PREFIX + SHADOW + TEST):
        cells = dict(zip(levels[0], rng.sample(range(100, 10000), width), strict=True))
        for targets, sources in zip(levels, levels[1:]):
            addrs = rng.sample(targets, width) if distinct else rng.choices(targets, k=width)
            cells.update(zip(sources, addrs, strict=True))
        cells[root] = rng.choice(levels[depth - 1])
        for d in distractors:
            cells[d] = rng.choice(levels[depth - 1])
        addr = root
        for _ in range(depth):
            addr = cells[addr]
        # With offset, the external pointer encoding no longer names a physical port.
        x = tuple(cells[i] + (offset if cells[i] < 100 else 0) for i in sorted(cells))
        yield x, cells[addr]


@dataclass
class Replay:
    words: tuple
    image: Tape
    hits: int
    steps: list


def replay(words, rows, out, cost):
    """Each proposal starts from its own clean image, even after a failed trial."""
    tape = Tape.assemble([0] * (out - 1), words)
    hits = 0
    steps = []
    cost["replays"] += 1
    for ports, actual in rows:
        run = execute(tape, limit=MAX_WORDS, inputs=ports)
        cost["vm_units"] += run.cost
        if run.status != "end":
            return None
        hits += run.image.cells[out] == actual
        steps.append(run.steps)
        tape = run.image
    return Replay(words, tape, hits, steps)


def source_goals(steps, ports, out, actual):
    """Reverse the last writes. An earlier write may have supplied a fetched address.

    For a needed value, collect all read-only cells that could supply it at
    that step. This inversion is valid only for this straight-line COPY subset.
    """
    need = {out: {actual}}
    for step in reversed(steps):
        if step.target not in need:
            continue
        wanted = need.pop(step.target)
        field = out + 1 + step.pc * WIDTH + 2
        need[field] = {addr for addr, value in ports.items() if value in wanted}
    return need


def prepend(words, base, field, source):
    """Relocate writes to existing code as the instruction block moves."""
    shifted = tuple((op, dst + WIDTH if dst >= base else dst, a, b, c, guard)
                    for op, dst, a, b, c, guard in words)
    return (instruction("copy", field + WIDTH, source), *shifted)


def ranked(parent, rows, out, mode, seed, cost):
    base = out + 1
    fields = [base + WIDTH * i + 2 for i in range(len(parent.words))]
    choices = list(product(fields, range(2, out)))
    Random(seed + len(fields)).shuffle(choices)
    if mode != "blind":
        goals = [source_goals(steps, ports, out, y) for steps, (ports, y)
                 in zip(parent.steps, rows, strict=True)]
        if mode == "shuffled":
            Random(seed + 10000 + len(fields)).shuffle(goals)
        if mode == "support":
            # Preserve only which addresses were observed at each site, not
            # which option explained any particular row.
            support = {}
            for g in goals:
                for field, addresses in g.items():
                    support.setdefault(field, set()).update(addresses)
            goals = [support] * len(rows)

        def score(pair):
            field, source = pair
            if mode == "path":
                return sum(field in g for g in goals)
            return sum(ports[source] in g[field] for (ports, _), g in zip(rows, goals, strict=True)
                       if field in g)

        cost["field_checks"] += len(choices) * len(rows)
        choices.sort(key=score, reverse=True)
    return choices


def discover(history, mode, *, seed, budget):
    """No task, depth, valid pointer path, intermediate target or future labels."""
    if mode not in MODES or budget < 1 or not history:
        raise ValueError("invalid search")
    n = len(history[0][0])
    out = n + 2
    rows = [(dict(enumerate(x, 2)), y) for x, y in history]
    cost = dict(replays=0, vm_units=0, field_checks=0)
    direct = [replay((instruction("copy", out, src),), rows, out, cost) for src in range(2, out)]
    parent = max(direct, key=lambda r: r.hits)
    path = [parent.hits]
    for _ in range(MAX_WORDS - 1):
        if parent.hits == len(rows):
            break
        choices = ranked(parent, rows, out, mode, seed, cost)
        best = None
        for field, source in choices[:budget]:
            words = prepend(parent.words, out + 1, field, source)
            candidate = replay(words, rows, out, cost)
            if candidate is not None and (best is None or candidate.hits > best.hits):
                best = candidate
                if best.hits == len(rows):
                    break
        if best is None or (mode == "strict" and best.hits <= parent.hits) or (
                mode == "no_drop" and best.hits < parent.hits):
            break
        parent = best
        path.append(best.hits)
    info = dict(**cost, path=path, words=parent.words)
    if parent.hits != len(rows):
        return None, info
    ports = tuple((f"x{i}", 2 + i) for i in range(n))
    return RuleProgram(parent.image, ports, out, len(parent.words), limit=MAX_WORDS), info


def trial(rows, mode, seed, budget=3):
    """Promote only from actual post-discovery facts, count failed searches too."""
    program, info = discover(rows[:PREFIX], mode, seed=seed, budget=budget)
    info.update(promoted=None, uses=0, correct=0)
    if program is None:
        return info
    rt = SelfGrowingRuntime([name for name, _ in program.inputs],
                            kernel_config=KernelConfig(min_shadow_trials=SHADOW),
                            growth_config=GrowthConfig(min_facts_to_study=len(rows) + 1))
    for i, (x, y) in enumerate(rows):
        if i == PREFIX:
            eid = rt.propose_program(program)
        receipt = rt.predict(x)
        if i >= PREFIX + SHADOW:
            used = receipt.chosen_expr_id == eid
            info["uses"] += int(used)
            info["correct"] += int(used and receipt.formal_pred == y)
        report = rt.settle(receipt, float(y))
        if i >= PREFIX and eid in report["promoted"]:
            info["promoted"] = i
        if i == PREFIX + SHADOW:
            steps = [r.details for r in rt.kernel.ledger.records.values()
                     if r.ref.fact == receipt.fact_ref and r.ref.lane == "tape"
                     and r.status == "executed" and r.version == eid]
            info["first_test"] = dict(x=x, predicted=receipt.formal_pred, actual=y, steps=steps)
    return info


def summarize(results):
    n = len(results)
    return dict(runs=n, nominated=sum(r["path"][-1] == PREFIX for r in results),
                promoted=sum(r["promoted"] is not None for r in results),
                perfect=sum(r["correct"] == TEST for r in results),
                **{k: sum(r[k] for r in results)/n for k in ("replays", "vm_units", "field_checks")})


def audit(budget=3):
    data = {}
    for name, depth, options in (("one", 1, {}), ("two", 2, {}), ("three", 3, {}),
                                 ("permutation", 3, dict(distinct=True)), ("offset", 2, dict(offset=50)),
                                 ("decoys", 3, dict(distinct=True, decoys=8)),
                                 ("replication", 3, dict(distinct=True, decoys=8))):
        group = {mode: [] for mode in MODES}
        for seed in (range(64, 88) if name == "replication" else range(40, 64)):
            rows = list(stream(seed, depth, **options))
            order_seed = seed + 8192 if name == "replication" else seed
            for mode in MODES:
                group[mode].append(dict(seed=seed, order_seed=order_seed, **trial(rows, mode, order_seed, budget)))
        data[name] = group
    stats = {name: {mode: summarize(runs) for mode, runs in group.items()} for name, group in data.items()}
    return dict(budget=budget, summary=stats, trials=data)


if __name__ == "__main__":
    result = audit()
    path = Path("results/self_growing/sequence_growth.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    for name, group in result["summary"].items():
        print(name, {mode: s["perfect"] for mode, s in group.items()})
