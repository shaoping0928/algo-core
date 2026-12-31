"""Can two guarded COPY instructions learn different ways to remember a node?

This is an external search over a small instruction space, not a new runtime
policy. Only the environment sees the task. Discovery receives input/output
history, never a desired register, guard, jump, or intermediate write.
"""
import argparse
from itertools import product
from random import Random

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime
from core.self_growing.tape import ALWAYS, PC, WIDTH, Tape, execute, instruction


PORTS = tuple((f"x{i}", i + 2) for i in range(4))
OUT = 6
DATA = (0, 0, 0, 0, 0, 2)  # Four read-only ports, persistent output, constant 2.
BASE = len(DATA) + 2
CELLS = range(2, BASE)
PREFIX, SHADOW, TEST = 24, 24, 96


def samples(task, seed):
    """The reference and value streams have identical inputs, including addresses."""
    if task not in ("reference", "value", "skip"):
        raise ValueError("unknown task")
    rng = Random(seed)
    slot, old = 3, 0
    for i in range(PREFIX + SHADOW + TEST):
        q = rng.choice((0, 0, 0, 3, 4, 5)) if i else 3
        nums = rng.sample(range(10, 1000), 3)
        if task == "skip":
            q = int(q == 0)
            if not q:
                old = nums[0]
        else:
            if q:
                slot = q
            if q or task == "reference":
                old = nums[slot - 3]
        yield (q, *nums), old


def candidates(*, parent=None, writable_code=True, jumps=True):
    """Try single-field edits of an existing sequence or grow from one to two words."""
    lengths = (len(parent),) if parent else (1, 2)
    for n in lengths:
        destinations = [PC, OUT] if jumps else [OUT]
        if writable_code:
            # Destination, source and guard fields of either word.
            destinations.extend(BASE + pc * WIDTH + k for pc in range(n) for k in (1, 2, 5))
        fields = {1: destinations, 2: CELLS, 5: (ALWAYS, *CELLS)}
        if parent:
            if any(w[1] not in destinations for w in parent):
                raise ValueError("parent exceeds search space")
            yield parent
            for pc, word in enumerate(parent):
                for k, choices in fields.items():
                    for x in choices:
                        if x != word[k]:
                            edit = (*word[:k], x, *word[k + 1:])
                            yield (*parent[:pc], edit, *parent[pc + 1:])
            continue
        words = [instruction("copy", dst, src, when=guard)
                 for dst, src, guard in product(*fields.values())]
        for seq in product(words, repeat=n):
            # A program must be able to write the output or change a destination.
            if any(w[1] == OUT or (w[1] >= BASE and (w[1] - BASE) % WIDTH == 1) for w in seq):
                yield seq


def discover(history, **options):
    """Replay a complete prefix privately, rejecting any fault or mismatch."""
    if not history:
        raise ValueError("no settled facts")
    rows = [({cell: frame.node_map[name] for name, cell in PORTS}, frame.actual_y)
            for frame in history]
    tried = work = 0
    for seq in candidates(**options):
        tried += 1
        image = Tape.assemble(DATA, seq)
        for ports, y in rows:
            run = execute(image, limit=4, inputs=ports, trace=False)
            work += run.cost
            if run.status != "end" or run.image.cells[OUT] != y:
                break
            image = run.image
        else:
            return RuleProgram(image, PORTS, OUT, len(seq), limit=4), dict(
                words=seq, tried=tried, work=work)
    return None, dict(words=None, tried=tried, work=work)


def audit(task, seed=13, **options):
    """Only the runtime may promote an externally proposed candidate."""
    rt = SelfGrowingRuntime(
        [k for k, _ in PORTS], kernel_config=KernelConfig(min_shadow_trials=SHADOW),
        growth_config=GrowthConfig(min_facts_to_study=PREFIX + SHADOW + TEST + 1))
    result = dict(promoted=None, uses=0, correct=0, examples=[])
    for i, (x, y) in enumerate(samples(task, seed)):
        if i == PREFIX:
            program, search = discover(rt.store.short_term, **options)
            result.update(search)
            if program is None:
                return result
            eid = rt.propose_program(program)
        receipt = rt.predict(x)
        report = rt.settle(receipt, y)
        if report["promoted"]:
            result["promoted"] = i
        if i >= PREFIX + SHADOW:
            used = receipt.chosen_expr_id == eid
            result["uses"] += used
            result["correct"] += int(used and receipt.formal_pred == y)
            if len(result["examples"]) < 4:
                result["examples"].append((i, x, receipt.formal_pred, y))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[13])
    for seed in parser.parse_args().seeds:
        for label in ("skip", "reference", "value"):
            result = audit(label, seed)
            print(seed, label, result)
            control = dict(jumps=False) if label == "skip" else dict(writable_code=False)
            print(seed, label, "restricted search", audit(label, seed, **control))
            if label == "reference" and result["words"]:
                print(seed, "reference to value", audit("value", seed, parent=result["words"]))
