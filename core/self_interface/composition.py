"""Static macro composition for bounded ISA programs.

Composition inlines already-validated ``ProgramSpec`` parts into one larger
program.  Labels and temporary registers are namespaced by a per-call alias,
callee inputs are bound to caller operands, and callee outputs are copied to
caller temporaries.  The resulting program remains a plain ``ProgramSpec``
with no runtime callback or recursive call instruction.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .isa import (
    EFFECT_RANK,
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)


def _name(value: str, label: str, *, allow_dot: bool = False) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    if any(char.isspace() for char in value):
        raise ValueError(f"{label} must not contain whitespace")
    if "." in value and not allow_dot:
        raise ValueError(f"{label} must not contain dots")
    return value


@dataclass(frozen=True)
class ProgramCall:
    """One statically inlined call to a concrete program."""

    alias: str
    program: ProgramSpec
    inputs: Mapping[str, OperandRef] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "alias", _name(self.alias, "call alias"))
        if not isinstance(self.program, ProgramSpec):
            raise TypeError("call program must be a ProgramSpec")
        if not isinstance(self.inputs, Mapping):
            raise TypeError("call inputs must be a mapping")
        if not isinstance(self.outputs, Mapping):
            raise TypeError("call outputs must be a mapping")
        inputs = dict(self.inputs)
        outputs = dict(self.outputs)
        for name, operand in inputs.items():
            if not isinstance(name, str) or not name:
                raise TypeError("call input names must be nonempty strings")
            if not isinstance(operand, OperandRef):
                raise TypeError("call input bindings must be OperandRef")
        expected_inputs = {name for name, _ in self.program.inputs}
        if set(inputs) != expected_inputs:
            missing = sorted(expected_inputs - set(inputs))
            extra = sorted(set(inputs) - expected_inputs)
            raise ValueError(
                f"call {self.alias!r} input bindings mismatch: "
                f"missing={missing}, extra={extra}"
            )
        for name, destination in outputs.items():
            if not isinstance(name, str) or not name:
                raise TypeError("call output names must be nonempty strings")
            _name(destination, f"call {self.alias} output destination")
        expected_outputs = {name for name, _ in self.program.outputs}
        if set(outputs) != expected_outputs:
            missing = sorted(expected_outputs - set(outputs))
            extra = sorted(set(outputs) - expected_outputs)
            raise ValueError(
                f"call {self.alias!r} output bindings mismatch: "
                f"missing={missing}, extra={extra}"
            )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)


def _rewrite_operand(
    operand: OperandRef,
    alias: str,
    bindings: Mapping[str, OperandRef],
) -> OperandRef:
    if operand.kind == "temp":
        return OperandRef.temp(f"{alias}__{operand.ref}")
    if operand.kind == "input":
        if operand.ref not in bindings:
            raise ValueError(
                f"call {alias!r} instruction references unbound input "
                f"{operand.ref!r}"
            )
        return bindings[operand.ref]
    return operand


def compose_programs(
    name: str,
    calls: Sequence[ProgramCall],
    *,
    version: str = "1",
    inputs: Sequence[tuple[str, ValueType]] = (),
    outputs: Sequence[tuple[str, ValueType]] = (),
    output_map: Mapping[str, OperandRef] | None = None,
    max_fuel: int | None = None,
    max_depth: int | None = None,
    max_effect: Effect | None = None,
    max_cost: float | None = None,
    description: str = "",
) -> ProgramSpec:
    """Inline ``calls`` into one program with namespaced labels and temps."""

    if isinstance(calls, (str, bytes)) or not isinstance(calls, Sequence):
        raise TypeError("calls must be a sequence of ProgramCall")
    calls = tuple(calls)
    if not calls:
        raise ValueError("compose_programs requires at least one call")
    aliases: set[str] = set()
    destinations: set[str] = set()
    part_temps: set[str] = set()
    for call in calls:
        if not isinstance(call, ProgramCall):
            raise TypeError("calls must contain ProgramCall entries")
        if call.alias in aliases:
            raise ValueError(f"duplicate call alias: {call.alias!r}")
        aliases.add(call.alias)
        for destination in call.outputs.values():
            if destination in destinations:
                raise ValueError(
                    f"duplicate call output destination: {destination!r}"
                )
            destinations.add(destination)
        for instruction in call.program.instructions:
            for output in instruction.outputs:
                part_temps.add(f"{call.alias}__{output}")
    overlap = destinations & part_temps
    if overlap:
        raise ValueError(
            f"call output destinations collide with internal temps: "
            f"{sorted(overlap)}"
        )

    instructions: list[Instruction] = []
    provenance: list[tuple[str, str, str]] = []
    required_effect = Effect.PURE
    max_child_depth = 0
    source_fuel = 0
    copy_count = 0
    child_costs: list[float | None] = []

    for call in calls:
        program = call.program
        prov = (call.alias, program.name, program.version)
        provenance.append(prov)
        if EFFECT_RANK[program.max_effect] > EFFECT_RANK[required_effect]:
            required_effect = program.max_effect
        max_child_depth = max(max_child_depth, program.max_depth)
        source_fuel += program.max_fuel
        child_costs.append(program.max_cost)
        for instruction in program.instructions:
            rewritten_inputs = tuple(
                _rewrite_operand(operand, call.alias, call.inputs)
                for operand in instruction.inputs
            )
            rewritten_outputs = tuple(
                f"{call.alias}__{output}"
                for output in instruction.outputs
            )
            rewritten_label = (
                None
                if instruction.label is None
                else f"{call.alias}__{instruction.label}"
            )
            rewritten_target = (
                None
                if instruction.target is None
                else f"{call.alias}__{instruction.target}"
            )
            instructions.append(Instruction(
                instruction.opcode,
                rewritten_inputs,
                rewritten_outputs,
                copy.deepcopy(dict(instruction.params)),
                rewritten_label,
                rewritten_target,
            ))
        for output_name, _ in program.outputs:
            source = _rewrite_operand(
                program.output_map[output_name], call.alias, call.inputs,
            )
            destination = call.outputs[output_name]
            instructions.append(Instruction(
                "copy", (source,), (destination,),
            ))
            copy_count += 1

    if max_effect is None:
        effective_effect = required_effect
    else:
        if not isinstance(max_effect, Effect):
            raise TypeError("max_effect must be Effect or None")
        if EFFECT_RANK[required_effect] > EFFECT_RANK[max_effect]:
            raise ValueError(
                f"composed programs require effect {required_effect.value!r}, "
                f"which exceeds max_effect {max_effect.value!r}"
            )
        effective_effect = max_effect

    required_depth = max_child_depth + 1
    if max_depth is None:
        effective_depth = required_depth
    else:
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if max_depth < required_depth:
            raise ValueError(
                f"max_depth {max_depth} is smaller than required composition "
                f"depth {required_depth}"
            )
        effective_depth = max_depth

    effective_fuel = (
        source_fuel + copy_count if max_fuel is None else max_fuel
    )
    if type(effective_fuel) is not int or effective_fuel < 1:
        raise ValueError("max_fuel must be a positive integer")

    if max_cost is None and all(cost is not None for cost in child_costs):
        effective_cost = float(sum(child_costs)) + float(copy_count)
    else:
        effective_cost = max_cost

    metadata = {
        "composed": True,
        "parts": tuple(provenance),
    }
    return ProgramSpec(
        name,
        version=version,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        instructions=tuple(instructions),
        output_map={} if output_map is None else dict(output_map),
        max_fuel=effective_fuel,
        max_depth=effective_depth,
        max_effect=effective_effect,
        max_cost=effective_cost,
        description=description or "composed from " + ", ".join(
            f"{alias}:{prog_name}@{prog_version}"
            for alias, prog_name, prog_version in provenance
        ),
        metadata=metadata,
    )


__all__ = [
    "ProgramCall",
    "compose_programs",
]
