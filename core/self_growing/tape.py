"""Bounded execution of numeric nodes. Instructions occupy ordinary cells.

A word contains an atomic operator number, destination, three operand
addresses and an optional guard address. Writing PC transfers control.
Writing a word changes what a later fetch will execute, even in this run.
Only completed runs return a new image. There is no privileged host call.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from .operators import AtomicOp, default_atomic_seed


PC, LEFT = 0, 1
ALWAYS = -1
WIDTH = 6
_ATOMS = (*default_atomic_seed().values(), AtomicOp("copy", 1, float))
OPCODES = tuple(atom.name for atom in _ATOMS)


def instruction(op: str, dst: int, *sources: int, when: int = ALWAYS) -> tuple[int, ...]:
    """Assembly convenience. The machine also checks computed words at fetch."""
    code = OPCODES.index(op)
    if len(sources) != _ATOMS[code].arity:
        raise ValueError("wrong arity")
    return (code, dst, *sources, *([-1] * (3 - len(sources))), when)


def _number(value):
    return type(value) in (int, float) and abs(value) <= 1e12 and isfinite(value)


def _index(value, size):
    if not 0 <= value < size or int(value) != value:
        raise ValueError("invalid address or opcode")
    return int(value)


@dataclass(frozen=True, slots=True)
class Tape:
    """PC, remaining steps, user cells, then fixed-width instructions."""
    cells: tuple
    base: int

    def __post_init__(self):
        if (type(self.cells) is not tuple or type(self.base) is not int
                or not 2 <= self.base <= len(self.cells)
                or (len(self.cells) - self.base) % WIDTH or not all(map(_number, self.cells))):
            raise ValueError("invalid image")

    @classmethod
    def assemble(cls, data, words):
        cells = (0, 0, *data)
        flat = []
        for word in words:
            if len(word) != WIDTH:
                raise ValueError("wrong word width")
            flat.extend(word)
        return cls((*cells, *flat), len(cells))

    @property
    def size(self):
        return (len(self.cells) - self.base) // WIDTH

    def address(self, pc):
        return self.base + WIDTH * _index(pc, self.size)

    def word(self, pc):
        start = self.address(pc)
        return self.cells[start:start + WIDTH]


class Step(NamedTuple):
    pc: int
    word: tuple
    reads: tuple
    target: int | None
    before: float | None
    after: float | None
    next_pc: int
    cost: int


@dataclass(frozen=True, slots=True)
class Run:
    image: Tape
    status: str
    steps: tuple[Step, ...]
    cost: int

    def record(self, ledger, index, *, parent=None, status="executed", price=1.,
               phase="decision", version=None):
        """Publish the ordered trace on the caller's existing factual clock."""
        if not isfinite(price) or price < 0 or (self.cost and not self.steps):
            raise ValueError("nonnegative price and recorded trace required")
        for step in self.steps:
            parent = ledger.record(
                index, "tape", "step", parents=() if parent is None else (parent,),
                status=status, target=step.target, cost=price * step.cost,
                phase=phase, version=version,
                details={**step._asdict(), "exit": self.status}).ref
        return parent


def execute(image: Tape, *, limit: int, inputs=None, start=0, end=None, trace=True) -> Run:
    """Evaluate a private image in [start, end). Only end is a normal exit.

    The caller can expose read-only input cells for this invocation. Each
    fetch (including a skipped word) and each attempted atomic call cost
    one unit. A fault or timeout discards writes but retains the spent work.
    """
    if end is None:
        end = image.size
    if (type(limit) is not int or not 0 < limit <= 1e12 or type(start) is not int
            or type(end) is not int or not 0 <= start <= end <= image.size):
        raise ValueError("invalid execution bounds")
    mem = list(image.cells)
    ports = dict(inputs or ())
    for pos, value in ports.items():
        if type(pos) is not int or not 2 <= pos < image.base or not _number(value):
            raise ValueError("invalid input cell")
        mem[pos] = value
    pc = start
    steps = []
    cost = 0
    left = limit
    while left and pc != end:
        mem[PC], mem[LEFT] = pc, left
        left -= 1
        offset = image.base + pc * WIDTH
        word = tuple(mem[offset:offset + WIDTH])
        code, dst, a, b, c, guard = word
        reads = []
        target = before = after = None
        next_pc = pc + 1
        units = 1
        failed = False
        try:
            take = True
            if guard != ALWAYS:
                gate = _index(guard, len(mem))
                reads.append((gate, mem[gate]))
                take = mem[gate] != 0
            if take:
                op = _ATOMS[_index(code, len(_ATOMS))]
                target = _index(dst, len(mem))
                if target == LEFT or target in ports:
                    raise ValueError("read-only destination")
                before = mem[target]
                args = []
                for address in (a, b, c)[:op.arity]:
                    src = _index(address, len(mem))
                    args.append(mem[src])
                    reads.append((src, mem[src]))
                units += 1
                result = op.fn(*args)
                if not _number(result):
                    raise ValueError("undefined result")
                if target == PC:
                    next_pc = _index(result, end + 1)
                    if next_pc < start:
                        raise ValueError("jump outside execution range")
                after = result
                mem[target] = result
        except ValueError:
            failed = True
        cost += units
        if trace:
            steps.append(Step(pc, word, tuple(reads), target, before, after, next_pc, units))
        if failed:
            return Run(image, "fault", tuple(steps), cost)
        pc = next_pc
    if pc != end:
        return Run(image, "limit", tuple(steps), cost)
    mem[PC], mem[LEFT] = pc, left
    return Run(Tape(tuple(mem), image.base), "end", tuple(steps), cost)
