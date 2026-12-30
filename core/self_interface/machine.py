"""Validated, bounded interpreter for the self-interface capability ISA."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping

import numpy as np

from .intrinsics import (
    ATTRIBUTE_LAYERS,
    DEFAULT_GRAPH_FANOUT,
    GRAPH_DIRECTIONS,
    GRAPH_FIELDS,
    GRAPH_REDUCERS,
    MAX_GRAPH_FANOUT,
    PREDICTION_SOURCES,
    IntrinsicContext,
    SnapshotView,
    default_intrinsics,
    validate_prediction_head,
    validate_snapshot_ref,
)
from .isa import (
    EFFECT_RANK,
    MISSING,
    InstructionSpec,
    OperandRef,
    ProgramSpec,
    ValueType,
    default_instruction_specs,
)


class ProgramError(RuntimeError):
    """Runtime failure during validated program execution."""


class ProgramValidationError(ProgramError):
    """Static program contract failure."""


# A library version may differ from the underlying program's own version.
# Legacy resolvers returning just a program remain valid.
_CallResolver = Callable[[str, str | None], ProgramSpec | tuple[ProgramSpec, str]]
_AMBIGUOUS = object()


def _prediction_action(action):
    if action is MISSING or action is None:
        return None
    if isinstance(action, (int, np.integer)) and not isinstance(action, bool):
        return int(action)
    if isinstance(action, str) and action:
        return str(action)
    # Predictors may consume arbitrary input. Only settlement needs a stable ID.
    return _AMBIGUOUS


def _merge_actions(actions):
    """A derived value can depend on at most one distinct action to settle."""
    origin = None
    for action in actions:
        if action is None:
            continue
        if origin is not None and action != origin:
            return _AMBIGUOUS
        origin = action
    return origin


def _control_flow(instructions, labels):
    """Find the first unavoidable join of each branch (immediate postdominator).

    Build lazily for frames that actually branch on a conditional prediction.
    A synthetic exit unifies stops and fallthrough. Work backwards from it,
    intersecting the already-known chains of both successors until stable.
    """
    exit_pc = len(instructions)
    successors = []
    incoming = [[] for _ in range(exit_pc + 1)]
    for pc, instruction in enumerate(instructions):
        if instruction.opcode == "stop":
            edges = (exit_pc,)
        elif instruction.opcode == "jump":
            edges = (labels[instruction.target],)
        elif instruction.opcode in ("branch_if", "loop_bounded"):
            edges = (pc + 1, labels[instruction.target])
        else:
            edges = (pc + 1,)
        successors.append(edges)
        for target in edges:
            incoming[target].append(pc)

    order = [exit_pc]
    rank = {exit_pc: 0}
    for pc in order:
        for parent in incoming[pc]:
            if parent not in rank:
                rank[parent] = len(order)
                order.append(parent)
    joins = {exit_pc: exit_pc}
    changed = True
    while changed:
        changed = False
        for pc in order[1:]:
            # A path with no exit cannot establish a safe earlier join. Treat
            # it as a possible fuel failure for the purpose of provenance.
            paths = [
                node if node in rank else exit_pc
                for node in successors[pc] if node in joins or node not in rank
            ]
            left, right = paths[0], paths[-1]
            while left != right:
                if rank[left] > rank[right]:
                    left = joins[left]
                else:
                    right = joins[right]
            if joins.get(pc) != left:
                joins[pc] = left
                changed = True
    return successors, joins


@dataclass(frozen=True)
class ProgramResult:
    outputs: Mapping[str, Any]
    cost: float
    fuel_used: int
    staged_predictions: tuple[dict, ...]
    staged_attributes: tuple[dict, ...]
    staged_proposals: tuple[dict, ...]
    staged_edge_updates: tuple[dict, ...] = ()
    staged_graph_edits: tuple[dict, ...] = ()


@dataclass
class _CallBudget:
    steps: int = 0
    cost: float = 0.0
    max_fuel: int = 0
    max_cost: float | None = None
    max_depth: int = 0


@dataclass(frozen=True)
class _ValidatedCall:
    """The exact program and registered version checked at a call site."""

    program: ProgramSpec
    origin: tuple[str, str]
    calls: dict[int, _ValidatedCall]


@dataclass
class _FrameOutcome:
    outputs: dict[str, Any]
    output_actions: dict[str, Any]
    staged_predictions: tuple[dict, ...]
    staged_attributes: tuple[dict, ...]
    staged_proposals: tuple[dict, ...]
    staged_edge_updates: tuple[dict, ...]
    staged_graph_edits: tuple[dict, ...]


def _numeric(value, name="value") -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        raise ProgramError(f"{name} must be numeric, not bool")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProgramError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise ProgramError(f"{name} must be finite")
    return array


def _binary_numeric(left, right, operation: Callable, name: str):
    a = _numeric(left, f"{name} left")
    b = _numeric(right, f"{name} right")
    if a.ndim > 1 or b.ndim > 1:
        raise ProgramError(f"{name} supports scalar or 1-D vector values")
    try:
        result = operation(a, b)
    except (ZeroDivisionError, FloatingPointError, OverflowError, ValueError) as exc:
        raise ProgramError(f"{name} failed: {exc}") from exc
    if not np.isfinite(result).all():
        raise ProgramError(f"{name} produced a non-finite value")
    if np.ndim(result) == 0:
        return float(result)
    return np.asarray(result, dtype=float).reshape(-1).copy()


def _scalar_bool(value, name="condition") -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ProgramError(f"{name} must be bool")
    return bool(value)


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=True)
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy(item) for item in value)
    return value


class ProgramRuntime:
    """Compile-check and execute bounded ISA programs without side effects."""

    def __init__(
        self,
        specs: Mapping[str, InstructionSpec] | None = None,
        intrinsics: Mapping[str, Callable] | None = None,
    ) -> None:
        self.specs: dict[str, InstructionSpec] = dict(
            default_instruction_specs()
        )
        if specs:
            for name, spec in specs.items():
                if not isinstance(spec, InstructionSpec):
                    raise TypeError("specs must map names to InstructionSpec")
                self.specs[str(name)] = spec
        self.intrinsics: dict[str, Callable] = dict(default_intrinsics())
        if intrinsics:
            self.intrinsics.update(intrinsics)

    @staticmethod
    def _const_type(value) -> ValueType:
        if value is MISSING or value is None:
            return ValueType("missing")
        if isinstance(value, (bool, np.bool_)):
            return ValueType("bool")
        if isinstance(value, (int, np.integer)):
            return ValueType("integer")
        if isinstance(value, (float, np.floating)):
            return ValueType("scalar")
        if isinstance(value, str):
            return ValueType("key")
        if isinstance(value, (list, tuple, np.ndarray)):
            try:
                array = np.asarray(value, dtype=float)
            except (TypeError, ValueError, OverflowError):
                return ValueType("any")
            if array.ndim == 1 and array.size >= 1:
                return ValueType("vector", int(array.size))
            return ValueType("any")
        return ValueType("any")

    @staticmethod
    def _compatible(expected, actual) -> bool:
        if expected.kind == "any" or actual.kind == "any":
            return True
        if expected.kind == actual.kind:
            return expected.kind != "vector" or expected.width == actual.width
        return expected.kind == "scalar" and actual.kind == "integer"

    def _static_operand_type(
        self,
        operand: OperandRef,
        input_types: Mapping[str, ValueType],
        temp_types: Mapping[str, ValueType],
        *,
        where: str,
    ) -> ValueType:
        if operand.kind == "input":
            if operand.ref not in input_types:
                raise ProgramValidationError(
                    f"{where} references undeclared input {operand.ref!r}"
                )
            return input_types[operand.ref]
        if operand.kind == "temp":
            if operand.ref not in temp_types:
                raise ProgramValidationError(
                    f"{where} references undefined temp {operand.ref!r}"
                )
            return temp_types[operand.ref]
        if operand.kind == "const":
            return self._const_type(operand.value)
        if operand.kind == "key":
            return ValueType("key")
        return ValueType("any")

    def validate(
        self,
        program: ProgramSpec,
        *,
        call_resolver: _CallResolver | None = None,
    ) -> ProgramSpec:
        self._validate(program, call_resolver=call_resolver, stack=set(), bindings={})
        return program

    @staticmethod
    def _call_key(index: int, instruction) -> tuple[str, str | None]:
        params = instruction.params
        extra = set(params) - {"capability_id", "version"}
        if extra:
            raise ProgramValidationError(
                f"instruction {index} (call) has unsupported params: "
                f"{sorted(extra)}"
            )
        capability_id = params.get("capability_id")
        if (
            not isinstance(capability_id, str)
            or not capability_id
            or any(char.isspace() for char in capability_id)
        ):
            raise ProgramValidationError(
                f"instruction {index} (call) requires a nonempty capability_id"
            )
        version = params.get("version")
        if version is not None and (
            not isinstance(version, str) or not version
        ):
            raise ProgramValidationError(
                f"instruction {index} (call) version must be nonempty string or None"
            )
        return capability_id, version

    @staticmethod
    def _resolve_call(
        index: int,
        key: tuple[str, str | None],
        call_resolver: _CallResolver | None,
    ) -> tuple[ProgramSpec, tuple[str, str]]:
        capability_id, version = key
        if call_resolver is None:
            raise ProgramValidationError(
                f"instruction {index} (call) requires a call resolver"
            )
        try:
            callee = call_resolver(capability_id, version)
        except Exception as exc:
            raise ProgramValidationError(
                f"instruction {index} (call) cannot resolve "
                f"{capability_id!r}@{version!r}: {exc}"
            ) from exc
        if isinstance(callee, tuple) and len(callee) == 2:
            callee, version = callee
            if not isinstance(version, str) or not version:
                raise ProgramValidationError(
                    f"instruction {index} (call) resolver returned invalid version"
                )
        if not isinstance(callee, ProgramSpec):
            raise ProgramValidationError(
                f"instruction {index} (call) resolver returned "
                f"{type(callee).__name__}, expected ProgramSpec"
            )
        return callee, (capability_id, version or callee.version)

    def _validate(
        self,
        program: ProgramSpec,
        *,
        call_resolver,
        stack: set[int],
        bindings: dict[tuple[str, str | None], _ValidatedCall],
    ) -> dict[int, _ValidatedCall]:
        if not isinstance(program, ProgramSpec):
            raise TypeError("program must be a ProgramSpec")
        if id(program) in stack:
            raise ProgramValidationError("recursive program calls are not allowed")
        stack.add(id(program))
        try:
            labels = {
                item.label: index
                for index, item in enumerate(program.instructions)
                if item.label is not None
            }
            input_types = {name: value_type for name, value_type in program.inputs}
            temp_types: dict[str, ValueType] = {}
            calls: dict[int, _ValidatedCall] = {}
            for index, instruction in enumerate(program.instructions):
                spec = self.specs.get(instruction.opcode)
                if spec is None:
                    raise ProgramValidationError(
                        f"unknown instruction at {index}: {instruction.opcode}"
                    )
                if instruction.opcode == "call":
                    # Reuse shared subtrees but check the contract at every
                    # call site, including each caller's authority and depth.
                    key = self._call_key(index, instruction)
                    target = bindings.get(key)
                    if target is None:
                        callee, origin = self._resolve_call(index, key, call_resolver)
                    else:
                        callee, origin = target.program, target.origin
                    if len(instruction.inputs) != len(callee.inputs):
                        raise ProgramValidationError(
                            f"instruction {index} (call) expects "
                            f"{len(callee.inputs)} inputs, got "
                            f"{len(instruction.inputs)}"
                        )
                    if len(instruction.outputs) != len(callee.outputs):
                        raise ProgramValidationError(
                            f"instruction {index} (call) writes "
                            f"{len(instruction.outputs)} outputs, expected "
                            f"{len(callee.outputs)}"
                        )
                    if EFFECT_RANK[callee.max_effect] > EFFECT_RANK[program.max_effect]:
                        raise ProgramValidationError(
                            f"instruction {index} (call) target effect "
                            f"{callee.max_effect.value} exceeds program "
                            f"max_effect {program.max_effect.value}"
                        )
                    if program.max_depth < callee.max_depth + 1:
                        raise ProgramValidationError(
                            f"instruction {index} (call) requires max_depth >= "
                            f"{callee.max_depth + 1}, got {program.max_depth}"
                        )
                    if id(callee) in stack:
                        raise ProgramValidationError(
                            "recursive program calls are not allowed"
                        )
                    if target is None:
                        nested = self._validate(
                            callee, call_resolver=call_resolver, stack=stack,
                            bindings=bindings,
                        )
                        target = _ValidatedCall(callee, origin, nested)
                        bindings[key] = target
                    calls[index] = target
                    output_types = tuple(value_type for _, value_type in callee.outputs)
                else:
                    if len(instruction.inputs) != len(spec.inputs):
                        raise ProgramValidationError(
                            f"instruction {index} ({instruction.opcode}) expects "
                            f"{len(spec.inputs)} inputs, got {len(instruction.inputs)}"
                        )
                    if len(instruction.outputs) not in (0, len(spec.outputs)):
                        raise ProgramValidationError(
                            f"instruction {index} ({instruction.opcode}) writes "
                            f"{len(instruction.outputs)} outputs, expected "
                            f"0 or {len(spec.outputs)}"
                        )
                    if EFFECT_RANK[spec.effect] > EFFECT_RANK[program.max_effect]:
                        raise ProgramValidationError(
                            f"instruction {index} ({instruction.opcode}) effect "
                            f"{spec.effect.value} exceeds program max_effect "
                            f"{program.max_effect.value}"
                        )
                    output_types = spec.outputs
                if instruction.opcode in ("jump", "branch_if", "loop_bounded"):
                    if instruction.target is None or instruction.target not in labels:
                        raise ProgramValidationError(
                            f"instruction {index} ({instruction.opcode}) requires "
                            "a valid target label"
                        )
                elif instruction.target is not None and instruction.target not in labels:
                    raise ProgramValidationError(
                        f"instruction {index} targets unknown label {instruction.target!r}"
                    )
                if instruction.opcode == "const" and "value" not in instruction.params:
                    raise ProgramValidationError(
                        f"instruction {index} (const) requires params['value']"
                    )
                if instruction.opcode == "loop_bounded":
                    value = instruction.params.get("max_iterations")
                    if type(value) is not int or value < 1:
                        raise ProgramValidationError(
                            f"instruction {index} (loop_bounded) requires "
                            "positive integer max_iterations"
                        )
                if instruction.opcode == "slice":
                    for key in ("start", "length"):
                        value = instruction.params.get(key)
                        if type(value) is not int or value < 0:
                            raise ProgramValidationError(
                                f"instruction {index} (slice) requires "
                                f"nonnegative integer {key}"
                            )
                if instruction.opcode in ("emit_prediction", "emit_attribute"):
                    self._validate_emit_params(index, instruction.params)
                    if (instruction.opcode == "emit_prediction"
                            and instruction.params.get("target") is not None):
                        try:
                            validate_snapshot_ref(instruction.params["target"])
                        except ValueError as exc:
                            raise ProgramValidationError(
                                f"instruction {index} (emit_prediction) target: {exc}"
                            ) from exc
                elif instruction.opcode == "predict":
                    self._validate_predict_params(index, instruction.params)
                elif instruction.opcode == "neighbor_reduce":
                    self._validate_graph_params(index, instruction.params)
                elif instruction.opcode == "propose_operation":
                    for key in ("component", "operation"):
                        value = instruction.params.get(key)
                        if not isinstance(value, str) or not value:
                            raise ProgramValidationError(
                                f"instruction {index} (propose_operation) requires "
                                f"nonempty {key!r}"
                            )
                    extra = instruction.params.get("params", {})
                    if not isinstance(extra, Mapping):
                        raise ProgramValidationError(
                            f"instruction {index} (propose_operation) params must "
                            "be a mapping"
                        )
                elif instruction.opcode == "snapshot_read":
                    ref = instruction.params.get("ref")
                    try:
                        validate_snapshot_ref(ref)
                    except ValueError as exc:
                        raise ProgramValidationError(
                            f"instruction {index} (snapshot_read) requires a valid "
                            "snapshot reference"
                        ) from exc
                elif instruction.opcode == "query_residual":
                    target = instruction.params.get("target")
                    if not isinstance(target, str) or not target:
                        raise ProgramValidationError(
                            f"instruction {index} (query_residual) requires a "
                            "nonempty target"
                        )
                for name, out_type in zip(instruction.outputs, output_types):
                    existing = temp_types.get(name)
                    if existing is None:
                        temp_types[name] = out_type
                    elif existing != out_type:
                        temp_types[name] = ValueType("any")

            for index, instruction in enumerate(program.instructions):
                spec = self.specs[instruction.opcode]
                if instruction.opcode == "call":
                    expected_inputs = tuple(
                        value_type for _, value_type in calls[index].program.inputs
                    )
                else:
                    expected_inputs = spec.inputs
                for position, (operand, expected) in enumerate(
                    zip(instruction.inputs, expected_inputs)
                ):
                    actual = self._static_operand_type(
                        operand, input_types, temp_types,
                        where=f"instruction {index} ({instruction.opcode}) input {position}",
                    )
                    if not self._compatible(expected, actual):
                        raise ProgramValidationError(
                            f"instruction {index} ({instruction.opcode}) input "
                            f"{position} expects {expected.kind}"
                            + (f"[{expected.width}]" if expected.kind == "vector" else "")
                            + f", got {actual.kind}"
                            + (f"[{actual.width}]" if actual.kind == "vector" else "")
                        )
            for name, output_type in program.outputs:
                operand = program.output_map[name]
                actual = self._static_operand_type(
                    operand, input_types, temp_types, where=f"output {name}",
                )
                if not self._compatible(output_type, actual):
                    raise ProgramValidationError(
                        f"output {name} expects {output_type.kind}, got {actual.kind}"
                    )
            return calls
        finally:
            stack.discard(id(program))

    @staticmethod
    def _validate_emit_params(index: int, params: Mapping[str, Any]) -> None:
        if "source" in params and (
            not isinstance(params["source"], str)
            or params["source"] not in PREDICTION_SOURCES
        ):
            raise ProgramValidationError(
                f"instruction {index} has unsupported prediction source: "
                f"{params['source']!r}"
            )
        if "layer" in params and (
            not isinstance(params["layer"], str)
            or params["layer"] not in ATTRIBUTE_LAYERS
        ):
            raise ProgramValidationError(
                f"instruction {index} has unsupported attribute layer: "
                f"{params['layer']!r}"
            )
        horizon = params.get("horizon")
        if horizon is not None and (type(horizon) is not int or horizon < 1):
            raise ProgramValidationError(
                f"instruction {index} horizon must be a positive integer"
            )
        target = params.get("target")
        if target is not None and (not isinstance(target, str) or not target):
            raise ProgramValidationError(
                f"instruction {index} target must be a nonempty string"
            )
        key = params.get("key")
        if "key" in params and key is not None and (
            not isinstance(key, str) or not key
        ):
            raise ProgramValidationError(
                f"instruction {index} key must be a nonempty string"
            )
        confidence = params.get("confidence")
        if confidence is not None:
            if (
                isinstance(confidence, (bool, np.bool_))
                or not isinstance(confidence, (int, float, np.integer, np.floating))
            ):
                raise ProgramValidationError(
                    f"instruction {index} confidence must lie in [0, 1]"
                )
            try:
                value = float(confidence)
            except (OverflowError, ValueError) as exc:
                raise ProgramValidationError(
                    f"instruction {index} confidence must lie in [0, 1]"
                ) from exc
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ProgramValidationError(
                    f"instruction {index} confidence must lie in [0, 1]"
                )

    @staticmethod
    def _validate_graph_params(index: int, params: Mapping[str, Any]) -> None:
        reducer = params.get("reducer", "sum")
        if not isinstance(reducer, str) or reducer not in GRAPH_REDUCERS:
            raise ProgramValidationError(
                f"instruction {index} (neighbor_reduce) has unsupported "
                f"reducer: {reducer!r}"
            )
        direction = params.get("direction", "in")
        if not isinstance(direction, str) or direction not in GRAPH_DIRECTIONS:
            raise ProgramValidationError(
                f"instruction {index} (neighbor_reduce) has unsupported "
                f"direction: {direction!r}"
            )
        field = params.get("field", "weight")
        if not isinstance(field, str) or field not in GRAPH_FIELDS:
            raise ProgramValidationError(
                f"instruction {index} (neighbor_reduce) has unsupported "
                f"field: {field!r}"
            )
        max_fanout = params.get("max_fanout", DEFAULT_GRAPH_FANOUT)
        if (
            type(max_fanout) is not int
            or max_fanout < 1
            or max_fanout > MAX_GRAPH_FANOUT
        ):
            raise ProgramValidationError(
                f"instruction {index} (neighbor_reduce) max_fanout must be "
                f"an integer in [1, {MAX_GRAPH_FANOUT}]"
            )

    @staticmethod
    def _validate_predict_params(index: int, params: Mapping[str, Any]) -> None:
        try:
            validate_prediction_head(params.get("head"))
        except ValueError as exc:
            raise ProgramValidationError(f"instruction {index}: {exc}") from exc
        target = params.get("target")
        if target is not None and (not isinstance(target, str) or not target):
            raise ProgramValidationError(
                f"instruction {index} (predict) target must be a nonempty string"
            )
        if target is not None and params.get("targets") is not None:
            raise ProgramValidationError(
                f"instruction {index} (predict) accepts target or targets, not both"
            )
        horizon = params.get("horizon", 1)
        if type(horizon) is not int or horizon < 1:
            raise ProgramValidationError(
                f"instruction {index} (predict) horizon must be positive integer"
            )
        targets = params.get("targets")
        if targets is not None:
            if isinstance(targets, str):
                targets = (targets,)
            else:
                try:
                    targets = tuple(targets)
                except TypeError as exc:
                    raise ProgramValidationError(
                        f"instruction {index} (predict) targets must be sequence"
                    ) from exc
            if not targets or any(
                not isinstance(item, str) or not item for item in targets
            ):
                raise ProgramValidationError(
                    f"instruction {index} (predict) targets must be nonempty strings"
                )

    def _resolve(
        self,
        operand: OperandRef,
        inputs: Mapping[str, Any],
        temps: Mapping[str, Any],
        snapshot: SnapshotView,
    ):
        kind = operand.kind
        if kind == "const":
            return _copy(operand.value)
        if kind == "input":
            if operand.ref not in inputs:
                raise ProgramError(f"missing program input: {operand.ref}")
            return inputs[operand.ref]
        if kind == "temp":
            if operand.ref not in temps:
                raise ProgramError(f"missing temp: {operand.ref}")
            return temps[operand.ref]
        if kind == "core":
            if operand.ref in snapshot.core:
                return snapshot.core[operand.ref]
            try:
                integer = int(operand.ref)
            except ValueError:
                integer = None
            if integer is not None and integer in snapshot.core:
                return snapshot.core[integer]
            raise ProgramError(f"missing core value: {operand.ref}")
        if kind == "self":
            if operand.ref not in snapshot.channels:
                raise ProgramError(f"missing self channel: {operand.ref}")
            return snapshot.channels[operand.ref]
        if kind == "attr":
            if operand.ref not in snapshot.attributes:
                raise ProgramError(f"missing attribute: {operand.ref}")
            return snapshot.attributes[operand.ref]
        if kind == "key":
            return operand.ref
        if kind == "missing":
            return MISSING
        raise ProgramError(f"unknown operand kind: {kind}")

    def _builtin(self, opcode: str, inputs: tuple, params: Mapping[str, Any]):
        if opcode == "const":
            value = params["value"]
            if isinstance(value, (list, tuple)):
                array = np.asarray(value, dtype=float).reshape(-1)
                if not np.isfinite(array).all():
                    raise ProgramError("const vector is non-finite")
                return array.copy()
            if isinstance(value, (np.ndarray,)):
                array = np.asarray(value, dtype=float).reshape(-1)
                if not np.isfinite(array).all():
                    raise ProgramError("const vector is non-finite")
                return array.copy()
            if isinstance(value, (bool, np.bool_)):
                return bool(value)
            if isinstance(value, (int, np.integer)):
                return int(value)
            if isinstance(value, (float, np.floating)):
                try:
                    finite = isfinite(float(value))
                except (OverflowError, ValueError):
                    finite = False
                if not finite:
                    raise ProgramError("const value is non-finite")
                return float(value)
            if isinstance(value, str):
                return value
            if value is MISSING or value is None:
                return MISSING
            return _copy(value)
        if opcode in ("copy", "yield_value"):
            return _copy(inputs[0])
        if opcode in ("add", "sub", "mul", "div", "min", "max"):
            if opcode == "div":
                right = _numeric(inputs[1], "div right")
                if np.any(np.abs(right) < 1e-12):
                    raise ProgramError("division by zero")
            fn = {
                "add": np.add,
                "sub": np.subtract,
                "mul": np.multiply,
                "div": np.divide,
                "min": np.minimum,
                "max": np.maximum,
            }[opcode]
            return _binary_numeric(inputs[0], inputs[1], fn, opcode)
        if opcode in ("abs", "neg"):
            array = _numeric(inputs[0], opcode)
            result = np.abs(array) if opcode == "abs" else -array
            if not np.isfinite(result).all():
                raise ProgramError(f"{opcode} produced non-finite value")
            return float(result) if result.ndim == 0 else result.reshape(-1).copy()
        if opcode == "clamp":
            value = _numeric(inputs[0], "clamp value")
            low = _numeric(inputs[1], "clamp low")
            high = _numeric(inputs[2], "clamp high")
            if np.any(low > high):
                raise ProgramError("clamp low exceeds high")
            result = np.clip(value, low, high)
            if not np.isfinite(result).all():
                raise ProgramError("clamp produced non-finite value")
            return float(result) if result.ndim == 0 else result.reshape(-1).copy()
        if opcode in ("lt", "le", "gt", "ge", "eq"):
            left = _numeric(inputs[0], opcode)
            right = _numeric(inputs[1], opcode)
            if left.ndim != 0 or right.ndim != 0:
                raise ProgramError(f"{opcode} requires scalar operands")
            left, right = float(left), float(right)
            return bool({
                "lt": left < right,
                "le": left <= right,
                "gt": left > right,
                "ge": left >= right,
                "eq": left == right,
            }[opcode])
        if opcode in ("and", "or", "xor"):
            left = _scalar_bool(inputs[0], opcode)
            right = _scalar_bool(inputs[1], opcode)
            return {
                "and": left and right,
                "or": left or right,
                "xor": left != right,
            }[opcode]
        if opcode == "not":
            return not _scalar_bool(inputs[0], "not")
        if opcode == "select":
            condition = _scalar_bool(inputs[0], "select condition")
            chosen = inputs[1] if condition else inputs[2]
            return _copy(chosen)
        if opcode == "concat2":
            left = np.asarray(inputs[0], dtype=float).reshape(-1)
            right = np.asarray(inputs[1], dtype=float).reshape(-1)
            if not (np.isfinite(left).all() and np.isfinite(right).all()):
                raise ProgramError("concat2 inputs must be finite")
            return np.concatenate((left, right))
        if opcode == "slice":
            vector = _numeric(inputs[0], "slice vector")
            if vector.ndim != 1:
                raise ProgramError("slice requires a 1-D vector")
            start = int(params["start"])
            length = int(params["length"])
            if start + length > vector.size:
                raise ProgramError("slice out of range")
            return vector[start:start + length].copy()
        if opcode == "gather":
            vector = _numeric(inputs[0], "gather vector")
            if vector.ndim != 1:
                raise ProgramError("gather requires a 1-D vector")
            index = int(inputs[1])
            if index < 0 or index >= vector.size:
                raise ProgramError("gather index out of range")
            return float(vector[index])
        if opcode == "scatter":
            vector = _numeric(inputs[0], "scatter vector")
            if vector.ndim != 1:
                raise ProgramError("scatter requires a 1-D vector")
            index = int(inputs[1])
            if index < 0 or index >= vector.size:
                raise ProgramError("scatter index out of range")
            result = vector.copy()
            result[index] = float(inputs[2])
            if not np.isfinite(result).all():
                raise ProgramError("scatter produced non-finite value")
            return result
        if opcode == "length":
            vector = np.asarray(inputs[0], dtype=float).reshape(-1)
            return int(vector.size)
        raise ProgramError(f"unsupported builtin: {opcode}")

    @staticmethod
    def _coerce_inputs(program: ProgramSpec, inputs) -> dict[str, Any]:
        inputs = {} if inputs is None else dict(inputs)
        declared = {name for name, _ in program.inputs}
        extra = set(inputs) - declared
        if extra:
            raise ProgramError(
                f"unknown program inputs: {sorted(extra)}"
            )
        values = {}
        for name, value_type in program.inputs:
            if name not in inputs:
                raise ProgramError(f"missing program input: {name}")
            try:
                values[name] = value_type.coerce(inputs[name])
            except ValueError as exc:
                raise ProgramError(f"input {name}: {exc}") from exc
        return values

    def _run_frame(
        self,
        program: ProgramSpec,
        inputs,
        *,
        snapshot: SnapshotView,
        predictor,
        residuals: Mapping[str, Any] | None,
        calls: Mapping[int, _ValidatedCall],
        shared: _CallBudget,
        depth: int,
        input_actions: Mapping[str, Any],
        capability_origin: tuple[str, str] | None,
        caller_action=None,
    ) -> _FrameOutcome:
        input_values = self._coerce_inputs(program, inputs)
        labels = {
            item.label: index
            for index, item in enumerate(program.instructions)
            if item.label is not None
        }
        context = IntrinsicContext(
            snapshot=snapshot,
            predictor=predictor,
            residuals={} if residuals is None else dict(residuals),
            max_fuel=program.max_fuel,
        )
        tracked_effects = (
            context.staged_predictions, context.staged_proposals,
            context.staged_edge_updates, context.staged_graph_edits,
        )
        temps: dict[str, Any] = {}
        # Track provenance by data flow, never by the most recent predictor
        # call or the numeric equality of two predictions.
        temp_actions: dict[str, Any] = {}

        def action_of(operand):
            if operand.kind == "temp":
                return temp_actions.get(operand.ref)
            if operand.kind == "input":
                return input_actions.get(operand.ref)
            return None

        loop_counts: dict[int, int] = {}
        flow = None
        controls = {}
        control = caller_action
        timing_action = None
        pc = 0
        local_steps = 0
        local_cost = 0.0
        while pc < len(program.instructions):
            if local_steps >= program.max_fuel or shared.steps >= shared.max_fuel:
                raise ProgramError("program fuel exhausted")
            if pc in controls:
                del controls[pc]
                control = _merge_actions((caller_action, *controls.values()))
            instruction = program.instructions[pc]
            spec = self.specs[instruction.opcode]
            local_steps += 1
            shared.steps += 1
            local_cost += spec.cost
            shared.cost += spec.cost
            if (program.max_cost is not None
                    and local_cost > program.max_cost + 1e-12):
                raise ProgramError("program cost cap exceeded")
            if (shared.max_cost is not None
                    and shared.cost > shared.max_cost + 1e-12):
                raise ProgramError("program cost cap exceeded")
            context.steps = local_steps
            context.cost = local_cost
            if instruction.opcode == "call":
                call = calls[pc]
                callee = call.program
                if depth + 1 > shared.max_depth:
                    raise ProgramError("call depth exceeded")
                callee_inputs = {}
                callee_actions = {}
                for (name, value_type), operand in zip(
                    callee.inputs, instruction.inputs,
                ):
                    value = self._resolve(
                        operand, input_values, temps, snapshot,
                    )
                    callee_actions[name] = action_of(operand)
                    try:
                        callee_inputs[name] = value_type.coerce(value)
                    except ValueError as exc:
                        raise ProgramError(
                            f"instruction {pc} (call) input {name}: {exc}"
                        ) from exc
                outcome = self._run_frame(
                    callee,
                    callee_inputs,
                    snapshot=snapshot,
                    predictor=predictor,
                    residuals=context.residuals,
                    calls=call.calls,
                    shared=shared,
                    depth=depth + 1,
                    input_actions=callee_actions,
                    capability_origin=call.origin,
                    caller_action=control,
                )
                for name, (out, _) in zip(instruction.outputs, callee.outputs):
                    temps[name] = _copy(outcome.outputs[out])
                    temp_actions[name] = outcome.output_actions[out]
                context.staged_predictions.extend(outcome.staged_predictions)
                context.staged_attributes.extend(outcome.staged_attributes)
                context.staged_proposals.extend(outcome.staged_proposals)
                context.staged_edge_updates.extend(outcome.staged_edge_updates)
                context.staged_graph_edits.extend(outcome.staged_graph_edits)
                pc += 1
                continue
            resolved = []
            for operand, expected in zip(instruction.inputs, spec.inputs):
                value = self._resolve(
                    operand, input_values, temps, snapshot,
                )
                try:
                    resolved.append(expected.coerce(value))
                except ValueError as exc:
                    raise ProgramError(
                        f"instruction {pc} ({instruction.opcode}): {exc}"
                    ) from exc
            if instruction.opcode == "jump":
                pc = labels[instruction.target]
                continue
            if instruction.opcode in ("branch_if", "loop_bounded"):
                if instruction.opcode == "loop_bounded" and resolved[0]:
                    count = loop_counts.get(pc, 0) + 1
                    if count > int(instruction.params["max_iterations"]):
                        raise ProgramError(
                            f"instruction {pc} (loop_bounded) iteration cap"
                        )
                    loop_counts[pc] = count
                elif instruction.opcode == "loop_bounded":
                    loop_counts[pc] = 0
                target = labels[instruction.target]
                condition = action_of(instruction.inputs[0])
                if condition is not None and target != pc + 1:
                    if flow is None:
                        flow = _control_flow(program.instructions, labels)
                    successors, joins = flow
                    join = joins.get(pc, len(program.instructions))
                    controls[join] = _merge_actions((controls.get(join), condition))
                    control = _merge_actions((control, condition))
                    timing_action = _merge_actions((timing_action, condition))
                    # Keeping an old value by skipping an assignment also
                    # depends on the condition, even after control rejoins.
                    skipped = [pc + 1 if resolved[0] else target]
                    seen = {join, len(program.instructions)}
                    while skipped:
                        node = skipped.pop()
                        if node in seen:
                            continue
                        seen.add(node)
                        for name in program.instructions[node].outputs:
                            if name in temps:
                                temp_actions[name] = _merge_actions(
                                    (temp_actions[name], condition)
                                )
                        skipped.extend(successors[node])
                pc = target if resolved[0] else pc + 1
                continue
            if instruction.opcode == "stop":
                break
            if instruction.opcode == "predict":
                action = _merge_actions((
                    action_of(instruction.inputs[0]), _prediction_action(resolved[0]),
                ))
            elif instruction.opcode == "select":
                action = _merge_actions((
                    action_of(instruction.inputs[0]),
                    action_of(instruction.inputs[1 if resolved[0] else 2]),
                ))
            elif instruction.opcode in ("current_cost", "remaining_fuel"):
                action = timing_action
            else:
                action = _merge_actions(action_of(ref) for ref in instruction.inputs)
            if control is not None:
                action = _merge_actions((control, action))
            try:
                if instruction.opcode in self.intrinsics:
                    starts = tuple(map(len, tracked_effects))
                    result = self.intrinsics[instruction.opcode](
                        tuple(resolved), instruction.params, context,
                    )
                    # Only stamp effects of this instruction. Nested calls have
                    # already attached the version that actually emitted them.
                    if capability_origin is not None:
                        cid, version = capability_origin
                        for records, start in zip(tracked_effects, starts):
                            for staged in records[start:]:
                                staged["capability_id"] = cid
                                staged["capability_version"] = version
                    predictions = context.staged_predictions[starts[0]:]
                    proposals = context.staged_proposals[starts[1]:]
                    if action is _AMBIGUOUS and (predictions or proposals):
                        raise ProgramError(
                            f"instruction {pc} ({instruction.opcode}) cannot stage "
                            "mixed or unsupported action IDs"
                        )
                    for staged in predictions:
                        staged["action_id"] = action
                    # A proposal's guard and score determine whether the bound
                    # program runs. Keep that condition separate from its inputs.
                    if action is not None:
                        for staged in proposals:
                            staged["action_id"] = action
                else:
                    result = self._builtin(
                        instruction.opcode, tuple(resolved), instruction.params,
                    )
            except ProgramError:
                raise
            except Exception as exc:
                raise ProgramError(
                    f"instruction {pc} ({instruction.opcode}) failed: {exc}"
                ) from exc
            if spec.outputs:
                values = (
                    tuple(result)
                    if isinstance(result, tuple) and len(spec.outputs) > 1
                    else (result,)
                )
                if len(values) != len(spec.outputs):
                    raise ProgramError(
                        f"instruction {pc} returned {len(values)} outputs, "
                        f"expected {len(spec.outputs)}"
                    )
                coerced = []
                for value, value_type in zip(values, spec.outputs):
                    try:
                        coerced.append(value_type.coerce(value))
                    except ValueError as exc:
                        raise ProgramError(
                            f"instruction {pc} ({instruction.opcode}) output: {exc}"
                        ) from exc
                if instruction.outputs:
                    for name, value in zip(instruction.outputs, coerced):
                        temps[name] = value
                        temp_actions[name] = action
            elif instruction.outputs:
                raise ProgramError(
                    f"instruction {pc} ({instruction.opcode}) has no outputs"
                )
            pc += 1

        outputs = {}
        for name, value_type in program.outputs:
            value = self._resolve(
                program.output_map[name], input_values, temps, snapshot,
            )
            try:
                outputs[name] = value_type.coerce(value)
            except ValueError as exc:
                raise ProgramError(f"output {name}: {exc}") from exc
        return _FrameOutcome(
            outputs=outputs,
            output_actions={
                name: _merge_actions((caller_action, action_of(program.output_map[name])))
                for name in outputs
            },
            staged_predictions=tuple(context.staged_predictions),
            staged_attributes=tuple(context.staged_attributes),
            staged_proposals=tuple(context.staged_proposals),
            staged_edge_updates=tuple(context.staged_edge_updates),
            staged_graph_edits=tuple(context.staged_graph_edits),
        )

    def execute(
        self,
        program: ProgramSpec,
        inputs: Mapping[str, Any] | None = None,
        *,
        snapshot: SnapshotView | None = None,
        predictor=None,
        residuals: Mapping[str, Any] | None = None,
        call_resolver: _CallResolver | None = None,
        capability_origin: tuple[str, str] | None = None,
        caller_action: int | str | None = None,
    ) -> ProgramResult:
        """Run a program under the action condition of its caller, if any.

        A selected proposal guards the entire bound invocation, including
        constant predictions and nested calls. Independently invoked programs
        start unconditioned and acquire origins from their own data and branches.
        """
        # A predictor can change the library while running. Resolve again only
        # on the next execution, never between validation and a nested call.
        calls = self._validate(
            program, call_resolver=call_resolver, stack=set(), bindings={},
        )
        if caller_action is not None:
            caller_action = _prediction_action(caller_action)
            if caller_action is _AMBIGUOUS or caller_action is None:
                raise ProgramError("unsupported caller action ID")
        if snapshot is None:
            snapshot = SnapshotView()
        elif not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be SnapshotView")
        shared = _CallBudget(
            max_fuel=program.max_fuel,
            max_cost=program.max_cost,
            max_depth=program.max_depth,
        )
        outcome = self._run_frame(
            program,
            inputs,
            snapshot=snapshot,
            predictor=predictor,
            residuals=residuals,
            calls=calls,
            shared=shared,
            depth=0,
            input_actions={},
            capability_origin=capability_origin,
            caller_action=caller_action,
        )
        return ProgramResult(
            outputs=outcome.outputs,
            cost=shared.cost,
            fuel_used=shared.steps,
            staged_predictions=tuple(
                _copy(item) for item in outcome.staged_predictions
            ),
            staged_attributes=tuple(
                _copy(item) for item in outcome.staged_attributes
            ),
            staged_proposals=tuple(
                _copy(item) for item in outcome.staged_proposals
            ),
            staged_edge_updates=tuple(
                _copy(item) for item in outcome.staged_edge_updates
            ),
            staged_graph_edits=tuple(
                _copy(item) for item in outcome.staged_graph_edits
            ),
        )


__all__ = [
    "ProgramError",
    "ProgramResult",
    "ProgramRuntime",
    "ProgramValidationError",
]
