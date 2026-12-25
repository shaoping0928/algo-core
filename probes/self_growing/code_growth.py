"""Can a pair of computed writes learn to change the next instruction?

The assumptions of this experiment live here, outside the instruction set.
Only the two numeric inputs and the final outcome are shown to the program.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import fsum, isclose
from random import Random

from core.arch.provenance import OperationRef
from core.self_growing import ImmutableKernel, UnifiedNodeStore
from core.self_growing.tape import OPCODES, Tape, WIDTH, execute, instruction as ins


# A replaceable starting image. The first word produces a number. Subsequent
# words, if present, run after the observation has been committed.
(CARRY, LO, HI, FIRST, LAST, DEST, TMP, A, B, OUT, FACT, ONE, CODE) = range(2, 15)
DATA = (0, OPCODES.index("add"), OPCODES.index("sub"), A, CODE, CODE + 3, 0, 0, 0, 0, 0, 1)
INITIAL = Tape.assemble(DATA, [ins("add", OUT, A, B)])
PORTS = ("a", "b")
NODES = ("vm.op", "vm.dst", "vm.left", "vm.right")


def writer():
    """An ordinary tape increments seven fields of its own first three words.

    The two generated calls each range over add/sub and six readable cells.
    The guarded write may change op, destination or either source address.
    The constants, wiring and the counter algorithm are all experiment seeds.
    """
    words = [INITIAL.word(0), ins("add", TMP, A, A), ins("add", CODE, A, A, when=TMP)]
    edits = [(CODE + 2 * WIDTH + 1, LAST, DEST)]
    for pc in (1, 2):
        pos = CODE + pc * WIDTH
        edits.extend([(pos, LO, HI), (pos + 2, FIRST, LAST), (pos + 3, FIRST, LAST)])
    words.append(ins("copy", CARRY, ONE))
    for pos, low, high in edits:
        words.extend([ins("add", pos, pos, ONE, when=CARRY),
                      ins("lt", CARRY, high, pos),
                      ins("copy", pos, low, when=CARRY)])
    return Tape.assemble(DATA, words)


def candidates(source, limit):
    """Fetch generated versions from the writer. No host-side word edits."""
    for _ in range(limit):
        tick = execute(source, start=3, limit=source.size - 3, trace=False)
        if tick.status != "end":
            raise ValueError("writer failed")
        source = tick.image
        yield Tape(source.cells[:source.address(3)], source.base), tick.cost
        if source.cells[CARRY]:
            break


def issue(tape, inputs, *, trace):
    return execute(tape, end=1, limit=1, inputs={A: inputs[0], B: inputs[1]}, trace=trace)


def feedback(tape, actual, *, trace):
    return execute(tape, start=1, limit=2, inputs={FACT: actual}, trace=trace)


def discover(history, *, limit=20736, source=None):
    """Offline replay can nominate one version, never authorize one."""
    if not history or type(limit) is not int or limit < 1:
        raise ValueError("expected settled history and a positive search bound")
    best = initial = None
    score = (float("inf"), 0)
    spent = tried = 0
    for candidate, cost in candidates(writer() if source is None else source, limit):
        spent += cost
        tried += 1
        lane = candidate
        error = work = 0
        for inputs, actual in history:
            prediction = issue(lane, inputs, trace=False)
            work += prediction.cost
            if prediction.status != "end":
                break
            error += abs(prediction.image.cells[OUT] - actual)
            if (error, work) >= score:
                break  # Both components are monotone lower bounds.
            update = feedback(prediction.image, actual, trace=False)
            work += update.cost
            if update.status != "end":
                break
            lane = update.image
        else:
            if (error, work) < score:
                # Keep the private state reached at the end of the prefix.
                # Replaying history grants no independent validation support.
                best, initial, score = lane, candidate, (error, work)
        spent += work
    words = [initial.word(i) for i in range(initial.size)] if initial else []
    return best, dict(candidates=tried, cost=spent, training_error=score[0] if best else None,
                      code=words)


@dataclass
class Lane:
    tape: Tape
    ref: OperationRef | None = None
    error: float = 0.
    cost: int = 0
    valid: bool = True

    def accept(self, run, kernel, index, shadow):
        self.ref = run.record(kernel.ledger, index, parent=self.ref,
                              status="shadow" if shadow else "executed")
        self.cost += run.cost
        self.tape = run.image
        self.valid &= run.status == "end"


def play(kernel, rows, live, trial=None):
    """Freeze both outputs before releasing feedback. No shared mutable tape."""
    events = []
    for inputs, actual in rows:
        i = kernel.fact_clock
        kernel.ensure_ready()
        state, nodes, _ = kernel.store.encode_working(inputs)
        words = live.tape.word(0)[:4]
        state = kernel.store.bank.annotate_inputs(state, dict(zip(NODES, words, strict=True)))
        nodes.update(kernel.store.bank.input_values(state))
        lanes = [live, trial] if trial and trial.valid else [live]
        runs = [issue(lane.tape, inputs, trace=True) for lane in lanes]
        for lane, run in zip(lanes, runs, strict=True):
            lane.accept(run, kernel, i, lane is trial)
        if not live.valid:
            raise RuntimeError("formal instruction fault")
        predicted = live.tape.cells[OUT]
        shadow = {"candidate": trial.tape.cells[OUT]} if trial and trial.valid else {}
        receipt = kernel.freeze_forecast(state.as_array(), nodes, predicted, "tape", None,
                                         shadow, sum(run.cost for run in runs), origin_ref=live.ref)
        outcome = kernel.commit_fact(receipt, actual)
        for lane in lanes:
            if not lane.valid:
                continue
            value = receipt.shadow_preds["candidate"] if lane is trial else receipt.formal_pred
            lane.error += abs(outcome["actual_y"] - value)
            run = feedback(lane.tape, outcome["actual_y"], trace=True)
            kernel.total_cost_spent += run.cost
            lane.accept(run, kernel, i, lane is trial)
            if lane is live:
                writes = tuple((s.target, s.before, s.after) for s in run.steps if s.after is not None)
        if not live.valid:
            raise RuntimeError("formal feedback fault")
        events.append(dict(index=i, inputs=inputs, output=predicted, actual=actual,
                           before=words, after=live.tape.word(0)[:4],
                           writes=writes))
    return events


def stream(seed, length, task):
    """Identical input prefixes across tasks. Only the observed outcomes differ."""
    if task not in ("drift", "inputs", "stable"):
        raise ValueError("unknown experiment")
    rng = Random(seed)
    flip = False
    wait = rng.randint(5, 10)
    for _ in range(length):
        a = rng.randint(-8, 8)
        b = a if rng.random() < .5 else rng.randint(-8, 8)
        yield (a, b), a - b if flip else a + b
        wait -= 1
        if not wait:
            if task == "drift":
                flip = not flip
            wait = rng.randint(5, 10)
        if task == "inputs":
            flip ^= a != b


def frozen_error(tape, rows):
    """Offline control. Keep the entry word and withhold subsequent writes."""
    losses = []
    for inputs, actual in rows:
        run = issue(tape, inputs, trace=False)
        if run.status != "end":
            return None
        losses.append(abs(run.image.cells[OUT] - actual))
    return fsum(losses) / len(losses)


def audit(task, seed=13, *, raw=False, limit=20736):
    rows = list(stream(seed, 144, task))
    store = UnifiedNodeStore(PORTS, max_short_term=len(rows))
    store.bank.register_internal_inputs(NODES)
    kernel = ImmutableKernel(store, stream="code")
    live = Lane(INITIAL)
    play(kernel, rows[:24], live)
    history = [(tuple(f.node_map[n] for n in PORTS), f.actual_y) for f in store.short_term]
    candidate, search = discover(history, limit=limit)
    origin = kernel.ledger.record(23, "tape", "search", cost=search["cost"],
                                  parents=(live.ref,), details=search).ref
    kernel.total_cost_spent += search["cost"]
    trial = Lane(candidate, origin) if candidate else None
    live.error = live.cost = 0
    play(kernel, rows[24:48], live, trial)
    price = kernel.config.eval_cost
    adopted = bool(trial and trial.valid and
                   trial.error + price * trial.cost < live.error + price * live.cost)
    check = dict(live=live.error, trial=trial.error if trial and trial.valid else None,
                 live_cost=live.cost, trial_cost=trial.cost if trial else 0, adopted=adopted)
    decision = kernel.ledger.record(47, "tape", "validate", phase="settle", details=check,
                                    parents=(live.ref, trial.ref) if trial else (live.ref,)).ref
    deployed = Lane(trial.tape if adopted else live.tape, decision)
    entry = deployed.tape
    events = play(kernel, rows[48:], deployed)
    if not isclose(kernel.total_cost_spent, fsum(r.cost for r in kernel.ledger.records.values())):
        raise RuntimeError("cost mismatch")
    return dict(task=task, seed=seed, search=search, check=check,
                validation_entry=candidate.word(0) if candidate else None,
                mae=deployed.error / len(events),
                baseline_mae=frozen_error(INITIAL, rows[48:]),
                frozen_mae=frozen_error(entry, rows[48:]),
                changes=sum(e["before"] != e["after"] for e in events),
                deployed_cost=deployed.cost, full_cost=kernel.total_cost_spent,
                **(dict(events=events) if raw else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    print(json.dumps([audit(name, args.seed, raw=args.raw)
                      for name in ("drift", "inputs", "stable")], allow_nan=False))
