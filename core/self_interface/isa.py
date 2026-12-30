"""Typed instruction/program contracts for the self-interface capability ISA.

The ISA is a small, task-agnostic, bounded dataflow/instruction layer.  It
defines types, operands, effects, program specs and built-in instruction
specifications; execution lives in ``machine.py`` and system intrinsics in
``intrinsics.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any, Mapping

import numpy as np


class Effect(str, Enum):
    """Authority level required by an instruction."""

    PURE = "pure"
    READ = "read"
    EMIT = "emit"
    PROPOSE = "propose"
    SYSTEM = "system"


EFFECT_RANK = {
    Effect.PURE: 0,
    Effect.READ: 1,
    Effect.EMIT: 2,
    Effect.PROPOSE: 3,
    Effect.SYSTEM: 4,
}


class _Missing:
    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()


def _finite_number(value) -> bool:
    if (
        not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, (bool, np.bool_))
    ):
        return False
    try:
        return isfinite(float(value))
    except (TypeError, OverflowError, ValueError):
        return False


@dataclass(frozen=True)
class ValueType:
    """Logical type of one value flowing through the ISA."""

    kind: str = "scalar"
    width: int = 1

    def __post_init__(self) -> None:
        kinds = ("scalar", "bool", "integer", "vector", "key", "missing", "any")
        if self.kind not in kinds:
            raise ValueError(f"unknown value type: {self.kind!r}")
        if type(self.width) is not int:
            raise ValueError("value width must be an integer")
        if self.kind == "vector":
            if self.width < 1:
                raise ValueError("vector width must be positive")
        elif self.width != 1:
            raise ValueError("non-vector value width must be 1")

    def accepts(self, value) -> bool:
        if self.kind == "any":
            return True
        if self.kind == "missing":
            return value is MISSING
        if value is MISSING:
            return False
        if self.kind == "scalar":
            return _finite_number(value)
        if self.kind == "bool":
            return isinstance(value, (bool, np.bool_))
        if self.kind == "integer":
            return isinstance(value, (int, np.integer)) and not isinstance(
                value, (bool, np.bool_),
            )
        if self.kind == "key":
            return isinstance(value, str) and bool(value)
        if self.kind == "vector":
            try:
                array = np.asarray(value, dtype=float).reshape(-1)
            except (TypeError, ValueError, OverflowError):
                return False
            return array.size == self.width and bool(np.isfinite(array).all())
        return False

    def coerce(self, value):
        if self.kind == "any":
            return _copy_value(value)
        if not self.accepts(value):
            raise ValueError(
                f"value {value!r} does not match {self.kind}"
                + (f"[{self.width}]" if self.kind == "vector" else "")
            )
        if self.kind == "scalar":
            return float(value)
        if self.kind == "bool":
            return bool(value)
        if self.kind == "integer":
            return int(value)
        if self.kind == "vector":
            return np.asarray(value, dtype=float).reshape(-1).copy()
        if self.kind == "key":
            return str(value)
        if self.kind == "missing":
            return MISSING
        return value


def _copy_value(value):
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=True)
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _copy_value(item) for key, item in value.items()}
    return value


def _channel_ref(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or "." in value:
        raise ValueError(f"{label} must be a nonempty name without dots")
    return value


@dataclass(frozen=True)
class OperandRef:
    """A typed address/constant reference used by an instruction."""

    kind: str
    ref: str = ""
    value: Any = field(default=None, compare=False, hash=False)

    KINDS = ("const", "input", "temp", "core", "self", "attr", "key")

    def __post_init__(self) -> None:
        if self.kind not in self.KINDS:
            raise ValueError(f"unknown operand kind: {self.kind!r}")
        if self.kind == "const":
            if self.ref:
                raise ValueError("constant operand must not have a ref")
            return
        if not isinstance(self.ref, str) or not self.ref:
            raise ValueError(f"{self.kind} operand requires a nonempty ref")
        if self.kind in ("input", "temp") and "." in self.ref:
            raise ValueError(f"{self.kind} name must not contain dots")

    @classmethod
    def const(cls, value) -> "OperandRef":
        return cls("const", value=value)

    @classmethod
    def input(cls, name: str) -> "OperandRef":
        return cls("input", ref=_channel_ref(name, "input name"))

    @classmethod
    def temp(cls, name: str) -> "OperandRef":
        return cls("temp", ref=_channel_ref(name, "temp name"))

    @classmethod
    def core(cls, name: str | int) -> "OperandRef":
        return cls("core", ref=str(name))

    @classmethod
    def self_channel(cls, component: str, channel: str) -> "OperandRef":
        component = _channel_ref(component, "component name")
        channel = _channel_ref(channel, "channel name")
        return cls("self", ref=f"{component}.{channel}")

    @classmethod
    def attribute(cls, layer: str, key: str) -> "OperandRef":
        layer = _channel_ref(layer, "attribute layer")
        if not isinstance(key, str) or not key:
            raise ValueError("attribute key must be nonempty")
        return cls("attr", ref=f"{layer}:{key}")

    @classmethod
    def key(cls, value: str) -> "OperandRef":
        return cls("key", ref=str(value))


@dataclass(frozen=True)
class InstructionSpec:
    opcode: str
    inputs: tuple[ValueType, ...] = ()
    outputs: tuple[ValueType, ...] = ()
    effect: Effect = Effect.PURE
    cost: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.opcode, str) or not self.opcode:
            raise ValueError("opcode must be nonempty")
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        if any(not isinstance(item, ValueType) for item in inputs + outputs):
            raise TypeError("instruction input/output must be ValueType")
        if any(not isinstance(item, Effect) for item in (self.effect,)):
            raise TypeError("effect must be an Effect")
        if (type(self.cost) not in (int, float)
                or not isfinite(float(self.cost)) or float(self.cost) < 0.0):
            raise ValueError("instruction cost must be finite and nonnegative")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "cost", float(self.cost))


@dataclass(frozen=True)
class Instruction:
    opcode: str
    inputs: tuple[OperandRef, ...] = ()
    outputs: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    label: str | None = None
    target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.opcode, str) or not self.opcode:
            raise ValueError("instruction opcode must be nonempty")
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        if any(not isinstance(item, OperandRef) for item in inputs):
            raise TypeError("instruction inputs must contain OperandRef")
        for name in outputs:
            _channel_ref(name, "output temp")
        if len(set(outputs)) != len(outputs):
            raise ValueError("duplicate output temp name")
        if self.label is not None:
            _channel_ref(self.label, "instruction label")
        if self.target is not None:
            _channel_ref(self.target, "instruction target")
        if not isinstance(self.params, Mapping):
            raise TypeError("instruction params must be a mapping")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "params", dict(self.params))


@dataclass(frozen=True)
class ProgramSpec:
    """Immutable, bounded program definition."""

    name: str
    version: str = "1"
    inputs: tuple[tuple[str, ValueType], ...] = ()
    outputs: tuple[tuple[str, ValueType], ...] = ()
    instructions: tuple[Instruction, ...] = ()
    output_map: Mapping[str, OperandRef] = field(default_factory=dict)
    max_fuel: int = 64
    max_depth: int = 0
    max_effect: Effect = Effect.PURE
    max_cost: float | None = None
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _channel_ref(self.name, "program name")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("program version must be nonempty")
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        for item in inputs + outputs:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("program inputs/outputs must be (name, ValueType)")
            _channel_ref(item[0], "program port name")
            if not isinstance(item[1], ValueType):
                raise TypeError("program port type must be ValueType")
        for label, ports in (("input", inputs), ("output", outputs)):
            names = [name for name, _ in ports]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate {label} name")
        instructions = tuple(self.instructions)
        if not instructions:
            raise ValueError("program requires at least one instruction")
        if any(not isinstance(item, Instruction) for item in instructions):
            raise TypeError("instructions must contain Instruction")
        if type(self.max_fuel) is not int or self.max_fuel < 1:
            raise ValueError("max_fuel must be a positive integer")
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if not isinstance(self.max_effect, Effect):
            raise TypeError("max_effect must be Effect")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("program metadata must be a mapping")
        if self.max_cost is not None:
            if (type(self.max_cost) not in (int, float)
                    or not isfinite(float(self.max_cost))
                    or float(self.max_cost) < 0.0):
                raise ValueError("max_cost must be finite and nonnegative")
            object.__setattr__(self, "max_cost", float(self.max_cost))
        output_names = [name for name, _ in outputs]
        mapping = dict(self.output_map)
        if not mapping:
            mapping = {name: OperandRef.temp(name) for name in output_names}
        if set(mapping) != set(output_names):
            raise ValueError("output_map must cover exactly declared outputs")
        if any(not isinstance(value, OperandRef) for value in mapping.values()):
            raise TypeError("output_map values must be OperandRef")
        labels = [item.label for item in instructions if item.label is not None]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate instruction label")
        label_set = set(labels)
        for index, item in enumerate(instructions):
            if item.target is not None and item.target not in label_set:
                raise ValueError(
                    f"instruction {index} targets unknown label {item.target!r}"
                )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "instructions", instructions)
        object.__setattr__(self, "output_map", mapping)
        object.__setattr__(self, "metadata", dict(self.metadata))


# ---------------------------------------------------------------------------
# Built-in instruction specifications


def _spec(opcode, inputs=(), outputs=(), effect=Effect.PURE, cost=1.0):
    return InstructionSpec(
        opcode, tuple(inputs), tuple(outputs), effect, cost,
    )


_ANY = ValueType("any")
_SCALAR = ValueType("scalar")
_BOOL = ValueType("bool")
_INTEGER = ValueType("integer")
_KEY = ValueType("key")


def default_instruction_specs() -> dict[str, InstructionSpec]:
    """Return the built-in pure/control/intrinsic instruction set."""
    specs = [
        _spec("const", (), (_ANY,)),
        _spec("copy", (_ANY,), (_ANY,)),
        _spec("yield_value", (_ANY,), (_ANY,)),
        *(
            _spec(opcode, (_ANY, _ANY), (_ANY,))
            for opcode in ("add", "sub", "mul", "div", "min", "max")
        ),
        _spec("abs", (_ANY,), (_ANY,)),
        _spec("neg", (_ANY,), (_ANY,)),
        _spec("clamp", (_ANY, _ANY, _ANY), (_ANY,)),
        *(
            _spec(opcode, (_ANY, _ANY), (_BOOL,))
            for opcode in ("lt", "le", "gt", "ge", "eq")
        ),
        *(
            _spec(opcode, (_BOOL, _BOOL), (_BOOL,))
            for opcode in ("and", "or", "xor")
        ),
        _spec("not", (_BOOL,), (_BOOL,)),
        _spec("select", (_BOOL, _ANY, _ANY), (_ANY,)),
        _spec("concat2", (_ANY, _ANY), (_ANY,)),
        _spec("slice", (_ANY,), (_ANY,)),
        _spec("gather", (_ANY, _INTEGER), (_ANY,)),
        _spec("scatter", (_ANY, _INTEGER, _SCALAR), (_ANY,)),
        _spec("length", (_ANY,), (_INTEGER,)),
        _spec("jump", (), ()),
        _spec("branch_if", (_BOOL,), ()),
        _spec("loop_bounded", (_BOOL,), ()),
        _spec("call", (), ()),
        _spec("stop", (), ()),
        # System intrinsics (handled by intrinsics.default_intrinsics()).
        _spec("snapshot_read", (), (_ANY,), Effect.READ),
        _spec("predict", (_ANY,), (_ANY,), Effect.READ),
        _spec("emit_prediction", (_ANY,), (_SCALAR,), Effect.EMIT),
        _spec("emit_attribute", (_ANY,), (_SCALAR,), Effect.EMIT),
        _spec("propose_operation", (_SCALAR,), (_SCALAR,), Effect.PROPOSE),
        _spec("query_residual", (), (_ANY,), Effect.READ),
        _spec("current_cost", (), (_SCALAR,), Effect.PURE, 0.0),
        _spec("remaining_fuel", (), (_INTEGER,), Effect.PURE, 0.0),
        # Graph relation intrinsics.
        _spec("neighbor_reduce", (_KEY, _KEY), (_ANY,), Effect.READ),
        _spec("edge_weight", (_KEY, _KEY, _KEY), (_ANY,), Effect.READ),
        _spec("edge_update", (_KEY, _KEY, _KEY, _SCALAR), (_SCALAR,), Effect.EMIT),
        _spec("bind_edge", (_KEY, _KEY, _KEY, _SCALAR), (_SCALAR,), Effect.PROPOSE),
        _spec("unbind_edge", (_KEY, _KEY, _KEY), (_SCALAR,), Effect.PROPOSE),
    ]
    result = {}
    for spec in specs:
        if spec.opcode in result:
            raise AssertionError(f"duplicate builtin spec: {spec.opcode}")
        result[spec.opcode] = spec
    return result


__all__ = [
    "EFFECT_RANK",
    "Effect",
    "Instruction",
    "InstructionSpec",
    "MISSING",
    "OperandRef",
    "ProgramSpec",
    "ValueType",
    "default_instruction_specs",
]
