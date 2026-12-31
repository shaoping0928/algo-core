"""Can subsequent use teach a retention decision when current results tie?

A synthetic, passive, single-slot test. Two COPY programs have the same current
outputs, write count and aggregate VM cost. A separate, bounded repair trial measures
each option's downstream value. No future label or repair result reaches decide().
"""
from itertools import product
from random import Random

from core.arch.decision_improvement import DecisionImprover
from core.self_growing.tape import ALWAYS, WIDTH, Tape, execute, instruction


# Input ports: pointer, two values, two independent flags and a write enable.
PORTS = (2, 3, 4, 5, 6, 7)
OUT = 8
BASE = OUT + 1
N = 24
TEST = 48
PARENTS = tuple((instruction("copy", BASE + WIDTH + 2, 2, when=guard),
                 instruction("copy", OUT, 3, when=7)) for guard in (5, 6))


def observations(seed, n):
    """Equal numbers of observations of each flag pair. Start at a common reset."""
    rng = Random(seed)
    flags = list(product((0, 1), repeat=2)) * (n // 4)
    flags.remove((1, 1))
    rng.shuffle(flags)
    for a, b in [(1, 1), *flags]:
        yield dict(zip(PORTS, (rng.choice((3, 4)), *rng.sample(range(20, 999), 2),
                               a, b, a * b), strict=True))


def current(program, rows):
    image = Tape.assemble([0] * (BASE - 2), program)
    reads = dict.fromkeys(PORTS, 0)
    work = hits = writes = 0
    previous = None
    for x in rows:
        if x[7]:
            previous = x[x[2]]
        run = execute(image, limit=2, inputs=x)
        assert run.status == "end"
        image = run.image
        work += run.cost
        hits += image.cells[OUT] == previous
        for step in run.steps:
            writes += step.target is not None
            for src, _ in step.reads:
                if src in reads:
                    reads[src] += 1
    return (hits, work, writes, *reads.values())


def alternatives(program):
    """Identical one-field repair space. Never update the original."""
    yield program
    for i, word in enumerate(program):
        for field, values in ((2, PORTS), (5, (ALWAYS, *PORTS))):
            for value in values:
                if word[field] != value:
                    edit = (*word[:field], value, *word[field + 1:])
                    yield (*program[:i], edit, *program[i + 1:])


def score(image, rows):
    hits = 0
    for obs, target in rows:
        run = execute(image, limit=2, inputs=obs, trace=False)
        if run.status != "end":
            return -1, None
        image = run.image
        hits += image.cells[OUT] == target
    return hits, image


def future(seed, flag):
    addr = None
    for x in observations(seed, N + TEST):
        if x[flag]:
            addr = x[2]
        yield x, x[addr]


def downstream(program, rows, edits=1):
    """Choose on an adaptation prefix, score only on the untouched suffix."""
    if edits not in (0, 1, 2):
        raise ValueError("expected a budget of 0, 1 or 2 field edits")
    pool = {program: None}
    for _ in range(edits):
        pool = dict.fromkeys(child for p in pool for child in alternatives(p))
    best = max((score(Tape.assemble([0] * (BASE - 2), p), rows[:N])
                for p in pool), key=lambda v: v[0])
    # Continue with the exact private state chosen on the adaptation prefix.
    hits, _ = score(best[1], rows[N:])
    return hits


def opportunity(seed, swap):
    pair = PARENTS[::-1] if swap else PARENTS
    rows = list(observations(seed, N))
    left, right = (current(p, rows) for p in pair)
    assert left[0] == N and left[:3] == right[:3]
    return pair, tuple(b - a for a, b in zip(left, right, strict=True))


def outcome(pair, seed, flag):
    rows = list(future(seed + 10000, flag))
    return tuple(downstream(p, rows) for p in pair)


def balanced(n, seed):
    order = [False, True] * (n // 2)
    Random(seed).shuffle(order)
    return order


def budget_check(seed=500):
    """Hold the programs and future fixed and change only the available repairs."""
    rows = list(future(seed + 10000, 5))
    return [tuple(downstream(p, rows, k) for p in PARENTS) for k in range(3)]


def audit():
    """False keeps the left program. Positive paired gain favors the right one."""
    names = ("hits", "work", "writes", *(f"reads_{i}" for i in PORTS))
    gates = dict(summary=DecisionImprover(names[:3]), trace=DecisionImprover(names))
    runs = []
    for block, flag in enumerate((5, 6, 6)):
        for i, swap in enumerate(balanced(64, 101 + block)):
            seed = block * 64 + i
            pair, signals = opportunity(seed, swap)
            votes = {k: gate.decide(signals[:len(gate.names)], False) for k, gate in gates.items()}
            a, b = outcome(pair, seed, flag)
            gates = {k: gates[k].updated(vote, b - a) for k, vote in votes.items()}
        scores = {k: [0, 0] for k in gates}
        for i, swap in enumerate(balanced(32, 991)):
            seed = 500 + i
            pair, signals = opportunity(seed, swap)
            votes = {k: gate.decide(signals[:len(gate.names)], False) for k, gate in gates.items()}
            for j, target in enumerate((5, 6)):
                reached = outcome(pair, seed, target)
                for k, vote in votes.items():
                    scores[k][j] += int(reached[vote.suggested] == TEST)
        rule = gates["trace"].active
        runs.append((flag, scores, rule.expression if rule else None))
    return runs, gates["trace"].events


def runtime_trial(policy, *, swap=False, relocate=False, scale=1., frames=29):
    """Two equal current outputs, but a source edit helps only one program.

    The first signal is constant for two steps. A guard on the first of
    those steps is harmless until a more precise input becomes useful.
    No private runner or repair routine is invoked by this probe.
    """
    from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime

    names = ("a", "b", "c") if relocate else ("u", "v", "w")
    ports = (4, 2, 3) if relocate else (2, 3, 4)
    rt = SelfGrowingRuntime(
        ("x",), context_names=names, retention=policy,
        growth_config=GrowthConfig(enable_internal_operands=False, enable_local_revision=True,
                                   enable_archive_wake=False, min_facts_to_study=17, study_cooldown=17),
        kernel_config=KernelConfig(min_shadow_trials=2))
    for guarded in (not swap, swap):
        word = instruction("copy", 5, ports[0], when=ports[2] if guarded else ALWAYS)
        tape = Tape.assemble([0] * 4, [word])
        rt.propose_program(RuleProgram(tape, tuple(zip(names, ports, strict=True)), 5, 1))
    reports = []
    for i in range(frames):
        sign = -scale if (i // 2) % 2 else scale
        coarse = .8 * sign
        precise = sign if i % 2 == 0 else coarse
        context = dict(zip(names, (coarse, precise, int(i % 2 == 0)), strict=True))
        reports.append(rt.settle(rt.predict([0.], context=context), precise))
    return rt, reports


def runtime_audit():
    from core.self_growing import RetentionPolicy

    policy = RetentionPolicy(mode="active")
    for i in range(24):
        rt, _ = runtime_trial(policy, swap=bool(i % 2))
        policy = rt.retention.fork()
    print("runtime training", policy.anchor_gate.count, policy.anchor_gate.events)
    for mode in ("shadow", "frozen"):
        errors = []
        for swap in (False, True):
            rt, reports = runtime_trial(policy.fork(mode=mode), swap=swap, relocate=True, scale=1.25)
            errors.extend(r["formal_err"] for r in reports[17:])
            print(mode, swap, reports[16]["processor"], reports[-1].get("anchor_feedback"))
        print(mode, "post-decision MAE", sum(errors) / len(errors))


if __name__ == "__main__":
    print("0, 1, 2 edits:", budget_check())
    results, history = audit()
    for row in results:
        print(row)
    for e in history:
        print(e["step"], e["action"], e["rule"])
    runtime_audit()
