"""Freeze a shadow's stateless dependencies into one bounded native program.

Only the new candidate changes identity. Its parents remain independently
selectable, and may later be retired without invalidating the candidate.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from typing import Callable

from ..program import RuleProgram
from ..tape import OPCODES, Tape, instruction
from .graph import GraphNode, UnifiedGraph
from .rule_paths import _plan


def _assemble(graph: UnifiedGraph, root: GraphNode, limit: int, permitted):
    # Link compiled programs rather than recursively expanding expression trees.
    # A diamond computes each ancestor once, with its actual fitted coefficients.
    data, words, inputs, outputs = [], [], {}, {}
    visiting = set()

    def cell(value=0.):
        data.append(value)
        return 1 + len(data)

    def emit(op, *sources):
        dst = cell()
        words.append(instruction(op, dst, *sources))
        return dst

    def link(node):
        name, program = node.node_id, node.program
        if name in outputs:
            return outputs[name]
        tape = program.tape
        if (name in visiting or name in graph.input_names or node.stateful
                or node.target_port != root.target_port
                or (node is not root and not node.is_active)
                or not 0 < program.split == tape.size <= min(program.limit, limit)
                or tape.base > 2 + 4 * tape.size or node.image != tape
                or len(visiting) >= limit
                or set(node.deps) != {k for k, _ in program.inputs}
                or (permitted is not None and not permitted(node))):
            raise ValueError("unsupported dependency")
        # Require straight-line, single-assignment code. No PC, clock, memory,
        # instruction writes or guarded paths can be relocated this way.
        plan = _plan(tape.base, tape.cells[tape.base:])
        if plan is None or any(addr in plan for _, addr in program.inputs):
            raise ValueError("unsupported program")
        visiting.add(name)
        local = {}
        for key, pos in program.inputs:
            if key == "feedback.actual":
                raise ValueError("feedback port")
            if key in graph.input_names:
                if key not in inputs:
                    inputs[key] = cell()
                local[pos] = inputs[key]
            else:
                local[pos] = link(graph.nodes[key])
        visiting.remove(name)
        if len(words) + tape.size + (0 if node is root else 4) > limit:
            raise ValueError("capsule instruction budget exceeded")
        for pos in range(2, tape.base):
            if pos not in local:
                local[pos] = cell(tape.cells[pos])
        for pc in range(tape.size):
            op, dst, *_ = tape.word(pc)
            _, sources = plan[dst]
            words.append(instruction(OPCODES[int(op)], local[dst], *(local[s] for s in sources)))
        result = local[program.output]
        if node is not root:
            # Tape accepts up to 1e12, but passing between graph nodes accepts
            # only 1e9. Preserve that stricter boundary even in an unused arm
            # of an eager select. Dividing by one is exact, by zero faults.
            outside = emit("gt", emit("abs", result), cell(1e9))
            result = emit("div", result, emit("sub", cell(1.), outside))
            outputs[name] = result
        return result

    output = link(root)
    return RuleProgram(Tape.assemble(data, words), tuple(inputs.items()), output,
                       len(words), limit), tuple(outputs)


def pack_candidate(
    graph: UnifiedGraph, node: GraphNode, *, max_steps: int = 128,
    permitted: Callable[[GraphNode], bool] | None = None,
) -> tuple[str, ...]:
    """Pack an unowned shadow in place, or leave it untouched and return ().

    Return the inlined IDs in dependency-first order for the provenance ledger.
    The caller starts a fresh paid validation window and records the new version.
    All work in the resulting program, including range checks, is metered by Tape.
    """
    if (node.status != "shadow" or node.live_uses or graph.nodes.get(node.node_id) is not node
            or "|capsule=" in node.canonical_key or type(max_steps) is not int or max_steps <= 0
            or not any(d in graph.nodes for d in node.deps)):
        return ()
    try:
        program, parents = _assemble(graph, node, min(max_steps, node.program.limit), permitted)
    except (KeyError, ValueError, RecursionError):
        return ()
    fingerprint = sha256(repr(program.key()).encode()).hexdigest()
    key = node.canonical_key + "|capsule=" + fingerprint
    if not parents or graph.has_canonical(node.target_port, key):
        return ()
    # The previous AST refers to external nodes and must not be used by the
    # vectorized runtime. The assembled program is now authoritative.
    updates = dict(program=program, image=program.tape, canonical_key=key,
                   deps=tuple(sorted(k for k, _ in program.inputs)),
                   expr_tree=None, scale=1., bias=0.,
                   label=f"capsule[{','.join(parents)}] {node.display()}")
    if permitted is not None and not permitted(replace(node, **updates)):
        return ()
    for attr, value in updates.items():
        setattr(node, attr, value)
    graph.invalidate_topo()
    return parents
