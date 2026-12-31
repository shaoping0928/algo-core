"""Audit alternative instruction sequences on the original COPY tasks.

The search is external. A replayed row gives no new evidence for promotion.
"""
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from random import Random

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime
from core.self_growing.tape import Tape, execute
from probes.self_growing.instruction_sequences import (
    DATA, OUT, PORTS, PREFIX, SHADOW, TEST, candidates, samples,
)


def replay(seq, rows, image=None):
    if image is None:
        image = Tape.assemble(DATA, seq)
    for x, expected in rows:
        run = execute(image, inputs={pos: x[i] for i, (_, pos) in enumerate(PORTS)},
                      limit=4, trace=False)
        if run.status != "end" or run.image.cells[OUT] != expected:
            return None
        image = run.image
    return image


def shifted(task, seed):
    """Hold control codes constant across arms, including the initial nonzero address."""
    rng = Random(seed)
    value, addr = 0, 3
    for x, _ in islice(samples(task, seed), TEST):
        q = x[0]
        values = tuple(rng.choice((-1, 0, 1)) for _ in range(3))
        if task == "skip":
            if not q:
                value = values[0]
        else:
            if q:
                addr = q
            if q or task == "reference":
                value = values[addr - 3]
        yield (q, *values), value


def exact_set(task, seed=13):
    rows = list(samples(task, seed))
    stress = list(shifted(task, 401))
    variants = {}
    for size, seq in enumerate(candidates(), 1):
        image = replay(seq, rows[:PREFIX])
        if image is None:
            continue
        variants[seq] = dict(rank=size, suffix=replay(seq, rows[PREFIX:], image) is not None,
                             stress=replay(seq, stress) is not None)
    return variants, size


def path_trace(task, seq, seed=13):
    rows = list(samples(task, seed))
    rt = SelfGrowingRuntime([k for k, _ in PORTS], kernel_config=KernelConfig(min_shadow_trials=SHADOW),
                            growth_config=GrowthConfig(min_facts_to_study=len(rows) + 1,
                                                       enable_local_revision=True))
    counts, example = Counter(), {}
    for i, (x, y) in enumerate(rows):
        if i == PREFIX:
            image = replay(seq, rows[:PREFIX])
            eid = rt.propose_program(RuleProgram(image, PORTS, OUT, len(seq), limit=4))
        receipt = rt.predict(x)
        report = rt.settle(receipt, float(y))
        if i < PREFIX + SHADOW:
            continue
        assert receipt.chosen_expr_id == eid and receipt.formal_pred == y
        writes = report["execution"]["transitions"]
        steps = [rt.kernel.ledger.records[ref].details for ref in reversed(rt.kernel.ledger.ordered_refs)
                 if ref.fact.index == i and ref.lane == "tape"
                 and rt.kernel.ledger.records[ref].status == "executed"]
        steps.reverse()
        assert sum(s["target"] is not None for s in steps) == len(writes)
        counts.update(fetched=len(steps), learned=len(writes), no_writes=int(not writes),
                      skipped=sum(s["target"] is None for s in steps))
        if i == 51:
            anchor = rt._select_revision_anchor()
            example = dict(frame=i, x=x, y=y, selected=eid, steps=steps, learned=len(writes),
                           revision_eligible=anchor is rt.bound_exprs[eid],
                           revision_ran=report["processor"]["instruction"] == "REVISE")
    return dict(counts=counts, example=example)


def audit():
    sets, stats = {}, {}
    for task in ("reference", "value", "skip"):
        found, n = exact_set(task)
        sets[task] = found
        first = next(iter(found))
        continued, reset = 0, 0
        for seed in range(13, 21):
            rows = list(samples(task, seed))
            image = replay(first, rows[:PREFIX])
            if image is not None:
                continued += replay(first, rows[PREFIX:], image) is not None
                reset += replay(first, rows[PREFIX:]) is not None
        stats[task] = dict(candidates=n, first=found[first], words=first, exact=len(found),
                           continued=continued, reset=reset,
                           same=sum(r["suffix"] for r in found.values()),
                           shifted=sum(r["stress"] for r in found.values()),
                           expected_random_first=(n + 1) / (len(found) + 1))
    transfer = {}
    for source, target in (("reference", "value"), ("value", "reference")):
        reachable = [sum(child in sets[target] for child in candidates(parent=parent))
                     for parent in sets[source]]
        transfer[source] = dict(target=target, reachable=Counter(reachable), first=reachable[0])
    ref = stats["reference"]["words"]
    edited = next(v for v in candidates(parent=ref) if v in sets["value"])
    traces = {t: path_trace(t, s["words"]) for t, s in stats.items()}
    traces["edited"] = path_trace("value", edited)
    return dict(stats=stats, transfer=transfer, edited=edited, traces=traces)


if __name__ == "__main__":
    result = audit()
    path = Path("results/self_growing/sequence_variants.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(result["stats"], result["transfer"])
    for task, trace in result["traces"].items():
        print(task, trace["counts"])
