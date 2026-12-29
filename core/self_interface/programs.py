"""Reusable, task-agnostic capability programs built from ISA primitives.

These factories only combine generic intrinsics and numeric operations.  They
never encode task names, task ids or task-specific branches.  Programs that
emit attributes/predictions have an ``EMIT`` effect ceiling; they cannot
propose operations or write core state.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

from .intrinsics import ATTRIBUTE_LAYERS, PREDICTION_SOURCES
from .isa import Effect, Instruction, OperandRef, ProgramSpec, ValueType


def _identifier(value: str) -> str:
    text = "".join(
        char if char.isalnum() else "_" for char in str(value)
    ).strip("_")
    return text or "program"


def _key(label: str) -> str:
    if not isinstance(label, str) or not label or any(ch.isspace() for ch in label):
        raise ValueError(f"{label!r} is not a valid attribute key")
    return label


def _confidence(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("confidence must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be numeric") from exc
    if not isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("confidence must lie in [0, 1]")
    return number


def _prediction_source(source: str) -> str:
    if source not in PREDICTION_SOURCES:
        raise ValueError(f"unsupported prediction source: {source!r}")
    return source


def _attribute_layer(layer: str) -> str:
    if layer not in ATTRIBUTE_LAYERS:
        raise ValueError(f"unsupported attribute layer: {layer!r}")
    return layer


def scalar_change_program(
    *, name: str = "scalar_change", version: str = "1",
) -> ProgramSpec:
    """Compute signed and absolute scalar change between two observations."""

    return ProgramSpec(
        name,
        version=version,
        inputs=(("current", ValueType("scalar")), ("previous", ValueType("scalar"))),
        outputs=(
            ("delta", ValueType("scalar")),
            ("magnitude", ValueType("scalar")),
        ),
        instructions=(
            Instruction(
                "sub",
                (OperandRef.input("current"), OperandRef.input("previous")),
                ("delta",),
            ),
            Instruction("abs", (OperandRef.temp("delta"),), ("magnitude",)),
        ),
        output_map={
            "delta": OperandRef.temp("delta"),
            "magnitude": OperandRef.temp("magnitude"),
        },
        max_fuel=4,
        max_effect=Effect.PURE,
        description="signed/absolute scalar change",
    )


def threshold_gate_program(
    *, name: str = "threshold_gate", version: str = "1",
) -> ProgramSpec:
    """Compare a scalar value with a threshold using a strict greater-than."""

    return ProgramSpec(
        name,
        version=version,
        inputs=(("value", ValueType("scalar")), ("threshold", ValueType("scalar"))),
        outputs=(("active", ValueType("bool")),),
        instructions=(
            Instruction(
                "gt",
                (OperandRef.input("value"), OperandRef.input("threshold")),
                ("active",),
            ),
        ),
        output_map={"active": OperandRef.temp("active")},
        max_fuel=2,
        max_effect=Effect.PURE,
        description="strict threshold gate",
    )


def passive_prediction_program(
    target: str,
    *,
    name: str | None = None,
    version: str = "1",
    horizon: int = 1,
    source: str = "passive",
    attribute_layer: str = "passive",
    attribute_key: str | None = None,
    confidence: float | None = None,
) -> ProgramSpec:
    """Predict one target from an action/state input and stage pending output.

    ``action`` may be ``MISSING`` (state-only prediction) or an action key.
    The program stages one ``PredictionRecord`` candidate plus one passive
    attribute; it cannot write core state or invoke an operation.
    """

    if not isinstance(target, str) or not target or any(
        ch.isspace() for ch in target
    ):
        raise ValueError("target must be a nonempty string without whitespace")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    _prediction_source(source)
    _attribute_layer(attribute_layer)
    key = (
        _key(f"prediction:{target}")
        if attribute_key is None
        else _key(attribute_key)
    )
    confidence = _confidence(confidence)
    params = {"target": target, "horizon": horizon}
    attribute_params: dict[str, Any] = {
        "layer": attribute_layer, "key": key,
    }
    if confidence is not None:
        attribute_params["confidence"] = confidence
    program_name = (
        f"passive_prediction_{_identifier(target)}" if name is None else name
    )
    return ProgramSpec(
        program_name,
        version=version,
        inputs=(("action", ValueType("any")),),
        outputs=(("prediction", ValueType("any")),),
        instructions=(
            Instruction(
                "predict",
                (OperandRef.input("action"),),
                ("prediction",),
                params,
            ),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("prediction"),),
                ("emitted",),
                {"target": target, "source": source, "horizon": horizon},
            ),
            Instruction(
                "emit_attribute",
                (OperandRef.temp("prediction"),),
                ("attributed",),
                attribute_params,
            ),
        ),
        output_map={"prediction": OperandRef.temp("prediction")},
        max_fuel=8,
        max_effect=Effect.EMIT,
        description=f"stage passive prediction and attribute for {target}",
    )


def residual_gate_program(
    target: str,
    *,
    name: str | None = None,
    version: str = "1",
    attribute_layer: str = "residual",
    attribute_key: str | None = None,
    confidence: float | None = None,
) -> ProgramSpec:
    """Emit a residual attribute only when residual magnitude exceeds input.

    Inputs: ``threshold`` scalar.  Outputs: ``magnitude`` scalar and
    ``active`` bool.  The residual read must resolve to a finite scalar from
    the residual/snapshot service; missing residuals fail explicitly instead
    of being treated as zero.
    """

    if not isinstance(target, str) or not target or any(
        ch.isspace() for ch in target
    ):
        raise ValueError("target must be a nonempty string without whitespace")
    _attribute_layer(attribute_layer)
    key = (
        _key(f"residual:{target}")
        if attribute_key is None
        else _key(attribute_key)
    )
    confidence = _confidence(confidence)
    attribute_params: dict[str, Any] = {
        "layer": attribute_layer, "key": key,
    }
    if confidence is not None:
        attribute_params["confidence"] = confidence
    program_name = (
        f"residual_gate_{_identifier(target)}" if name is None else name
    )
    return ProgramSpec(
        program_name,
        version=version,
        inputs=(("threshold", ValueType("scalar")),),
        outputs=(
            ("magnitude", ValueType("scalar")),
            ("active", ValueType("bool")),
        ),
        instructions=(
            Instruction(
                "query_residual", (), ("residual",), {"target": target},
            ),
            Instruction("abs", (OperandRef.temp("residual"),), ("magnitude",)),
            Instruction(
                "gt",
                (OperandRef.temp("magnitude"), OperandRef.input("threshold")),
                ("active",),
            ),
            Instruction("not", (OperandRef.temp("active"),), ("inactive",)),
            Instruction(
                "branch_if",
                (OperandRef.temp("inactive"),),
                (),
                target="skip",
            ),
            Instruction(
                "emit_attribute",
                (OperandRef.temp("magnitude"),),
                ("emitted",),
                attribute_params,
            ),
            Instruction(
                "copy",
                (OperandRef.temp("magnitude"),),
                ("magnitude_out",),
                label="skip",
            ),
            Instruction(
                "copy",
                (OperandRef.temp("active"),),
                ("active_out",),
            ),
        ),
        output_map={
            "magnitude": OperandRef.temp("magnitude_out"),
            "active": OperandRef.temp("active_out"),
        },
        max_fuel=12,
        max_effect=Effect.EMIT,
        description=f"gate residual attribute emission for {target}",
    )


def self_monitor_program(
    ref: str,
    *,
    name: str | None = None,
    version: str = "1",
    attribute_layer: str = "passive",
    attribute_key: str | None = None,
    confidence: float | None = None,
) -> ProgramSpec:
    """Read one snapshot reference and stage it as a passive attribute."""

    if not isinstance(ref, str) or ":" not in ref or any(
        ch.isspace() for ch in ref
    ):
        raise ValueError("ref must be 'kind:name' without whitespace")
    _attribute_layer(attribute_layer)
    key = _key(ref if attribute_key is None else attribute_key)
    confidence = _confidence(confidence)
    attribute_params: dict[str, Any] = {
        "layer": attribute_layer, "key": key,
    }
    if confidence is not None:
        attribute_params["confidence"] = confidence
    program_name = (
        f"self_monitor_{_identifier(ref)}" if name is None else name
    )
    return ProgramSpec(
        program_name,
        version=version,
        inputs=(),
        outputs=(("value", ValueType("any")),),
        instructions=(
            Instruction(
                "snapshot_read", (), ("value",), {"ref": ref},
            ),
            Instruction(
                "emit_attribute",
                (OperandRef.temp("value"),),
                ("emitted",),
                attribute_params,
            ),
        ),
        output_map={"value": OperandRef.temp("value")},
        max_fuel=4,
        max_effect=Effect.EMIT,
        description=f"monitor snapshot reference {ref}",
    )


__all__ = [
    "passive_prediction_program",
    "residual_gate_program",
    "scalar_change_program",
    "self_monitor_program",
    "threshold_gate_program",
]
