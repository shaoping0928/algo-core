"""Recover the data dependencies of a frozen V4 output from its forward Tape."""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping

from ..operators import default_atomic_seed
from ..tape import ALWAYS, OPCODES, PC, WIDTH, Run
from .graph import GraphNode


_ATOMS = default_atomic_seed()


@lru_cache(maxsize=512)
def _plan(base: int, code: tuple):
    """Cache only forward instructions. Never cache observations, state or gate values."""
    writers = {}
    read = set()
    for i in range(0, len(code), WIDTH):
        op, dst, a, b, c, guard = code[i:i + WIDTH]
        # V4 compiled expressions and wire_prev use straight-line, single-write
        # forward code. A guard, jump, code write or overwritten operand would
        # require a full trace rather than just the final cell image.
        if (guard != ALWAYS or not 0 <= op < len(OPCODES) or int(op) != op
                or not 2 <= dst < base or dst in read or dst in writers):
            return None
        name = OPCODES[int(op)]
        sources = (a, b, c)[:1 if name == "copy" else _ATOMS[name].arity]
        if any(not 2 <= s < base or s == dst for s in sources):
            return None
        read.update(sources)
        writers[int(dst)] = name == "select", tuple(map(int, sources))
    return writers


def execution_path(
    node: GraphNode, node_values: Mapping[str, float], *, run: Run | None = None,
) -> tuple[tuple[int, ...] | None, tuple[str, ...]]:
    """Return reached select decisions in preorder and distinct current input names.

    Both arms physically run on the Tape. Only the condition and chosen arm
    feed the output. Visit an outer switch first, then any switches inside
    its condition, then its chosen arm (0 for left, 1 for right). A straight
    expression has path (). Unsupported or failed runs give no evidence.

    Freeze callers pass the existing forward run. Standalone callers must
    use the pre-feedback image and inputs. A state register is historical
    context, never a claim about which past input originally formed it.
    """
    program = node.program
    if run is None:
        run = program.run(node_values, image=node.image, trace=False)
    image = run.image
    if (run.status != "end" or image.base != program.tape.base
            or image.size != program.tape.size or image.cells[PC] != program.split
            or abs(image.cells[program.output]) > 1e9):
        return None, ()
    code = slice(image.base, image.base + WIDTH * program.split)
    if image.cells[code] != node.image.cells[code]:
        return None, ()
    writers = _plan(image.base, image.cells[code])
    if writers is None:
        return None, ()

    inputs = {pos: name for name, pos in program.inputs if name != "feedback.actual"}
    path, deps, seen = [], [], set()
    pending = [program.output]
    while pending:
        pos = pending.pop()
        if pos in seen:
            continue
        seen.add(pos)
        if pos in inputs:
            deps.append(inputs[pos])
        elif pos in writers:
            switch, sources = writers[pos]
            if switch:
                # Let the same atomic operation choose between two side IDs.
                side = int(_ATOMS["select"].fn(image.cells[sources[0]], 0., 1.))
                path.append(side)
                sources = sources[0], sources[1 + side]
            pending.extend(reversed(sources))
    return tuple(path), tuple(deps)
