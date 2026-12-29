"""System intrinsics available to ISA programs.

Intrinsics mediate snapshot reads, predictor calls, pending prediction/attribute
emissions and operation proposals.  They only stage side effects on the
execution context; the program runtime validates and returns them to the host
for commit.  No intrinsic can write core state or execute an internal
operation directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Callable, Mapping

import numpy as np

from .isa import MISSING, InstructionSpec, default_instruction_specs


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=True)
    if isinstance(value, list):
        return [_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy(item) for item in value)
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    return value


def _finite_value(value, name="value") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite_value(item, f"{name}[{key}]")
        return
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool")
    if type(value) in (int, float, np.integer, np.floating):
        try:
            finite = isfinite(float(value))
        except (OverflowError, ValueError):
            finite = False
        if not finite:
            raise ValueError(f"{name} is non-finite")
        return
    if isinstance(value, (np.ndarray, list, tuple)):
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if array.ndim != 1:
            raise ValueError(f"{name} must be a scalar or 1-D vector")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values")
        return
    raise ValueError(f"{name} must be numeric")


@dataclass
class SnapshotView:
    """Read-only view supplied to a program execution."""

    clock: int = 0
    version: int = 0
    core: Mapping[str, Any] = field(default_factory=dict)
    channels: Mapping[str, Any] = field(default_factory=dict)
    attributes: Mapping[str, Any] = field(default_factory=dict)
    residuals: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class IntrinsicContext:
    """Staged execution context shared by intrinsic handlers."""

    snapshot: SnapshotView
    predictor: Any = None
    residuals: Mapping[str, Any] = field(default_factory=dict)
    steps: int = 0
    cost: float = 0.0
    max_fuel: int = 0
    staged_predictions: list[dict] = field(default_factory=list)
    staged_attributes: list[dict] = field(default_factory=list)
    staged_proposals: list[dict] = field(default_factory=list)


def _snapshot_lookup(snapshot: SnapshotView, kind: str, ref: str):
    if kind == "core":
        mapping = snapshot.core
        if ref in mapping:
            return mapping[ref]
        try:
            integer = int(ref)
        except ValueError:
            integer = None
        if integer is not None and integer in mapping:
            return mapping[integer]
        return MISSING
    if kind == "self":
        return snapshot.channels.get(ref, MISSING)
    if kind == "attr":
        return snapshot.attributes.get(ref, MISSING)
    if kind == "residual":
        return (
            snapshot.residuals.get(ref)
            if ref in snapshot.residuals
            else MISSING
        )
    return MISSING


def resolve_snapshot_ref(snapshot: SnapshotView, ref: str):
    if not isinstance(ref, str) or ":" not in ref:
        raise ValueError("snapshot reference must be 'kind:name'")
    kind, key = ref.split(":", 1)
    if kind == "residual":
        if key in snapshot.residuals:
            return _copy(snapshot.residuals[key])
        return MISSING
    if kind not in ("core", "self", "attr"):
        raise ValueError(f"unknown snapshot reference kind: {kind!r}")
    value = _snapshot_lookup(snapshot, kind, key)
    return _copy(value) if value is not MISSING else MISSING


PREDICTION_SOURCES = frozenset({"formal", "passive", "candidate", "component"})
ATTRIBUTE_LAYERS = frozenset({"passive", "residual", "control"})


def _predictor_call(context: IntrinsicContext, action, params: Mapping[str, Any]):
    predictor = context.predictor
    if predictor is None:
        raise ValueError("no predictor service is attached to the execution")
    target = params.get("target")
    targets = params.get("targets")
    if target is not None:
        if not isinstance(target, str) or not target:
            raise ValueError("predict target must be a nonempty string")
        if targets is not None:
            raise ValueError("predict accepts either target or targets, not both")
        targets = (target,)
        single_target = True
    else:
        single_target = False
        if isinstance(targets, str):
            targets = (targets,)
        elif targets is not None:
            try:
                targets = tuple(targets)
            except TypeError as exc:
                raise ValueError("predict targets must be a sequence") from exc
        if targets is not None:
            if not targets:
                raise ValueError("predict targets must not be empty")
            if any(not isinstance(item, str) or not item for item in targets):
                raise ValueError("predict targets must be nonempty strings")
    horizon = params.get("horizon", 1)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("predict horizon must be a positive integer")
    if action is MISSING:
        action = None
    method = getattr(predictor, "predict", None)
    if callable(method):
        result = method(
            context.snapshot, action, targets=targets, horizon=horizon,
        )
    elif callable(predictor):
        result = predictor(
            context.snapshot, action, targets=targets, horizon=horizon,
        )
    else:
        raise TypeError("predictor must be callable or expose predict()")
    if isinstance(result, Mapping):
        values = dict(result)
    elif hasattr(result, "values") and isinstance(result.values, Mapping):
        values = dict(result.values)
    else:
        raise TypeError("predictor must return a mapping of target values")
    for key, value in values.items():
        _finite_value(value, f"prediction[{key}]")
    if single_target:
        if target not in values:
            raise ValueError(f"predictor did not return requested target {target!r}")
        return values[target]
    return values


def _snapshot_read(inputs, params, context):
    ref = params.get("ref")
    return resolve_snapshot_ref(context.snapshot, ref)


def _predict(inputs, params, context):
    action = inputs[0] if inputs else MISSING
    return _predictor_call(context, action, params)


def _staged_prediction(target, value, source, horizon, context):
    if not isinstance(target, str) or not target:
        raise ValueError("emit_prediction requires a nonempty target")
    if source not in PREDICTION_SOURCES:
        raise ValueError(f"unsupported prediction source: {source!r}")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("emit_prediction horizon must be positive integer")
    _finite_value(value, f"prediction[{target}]")
    context.staged_predictions.append({
        "clock": int(context.snapshot.clock),
        "state_version": int(context.snapshot.version),
        "target": target,
        "value": _copy(value),
        "source": source,
        "horizon": horizon,
    })


def _emit_prediction(inputs, params, context):
    value = inputs[0] if inputs else MISSING
    target = params.get("target")
    source = params.get("source", "passive")
    if not isinstance(source, str):
        raise TypeError("emit_prediction source must be a string")
    horizon = params.get("horizon", 1)
    if isinstance(value, Mapping) and target is None:
        if not value:
            raise ValueError("emit_prediction mapping must not be empty")
        for name, item in value.items():
            _staged_prediction(name, item, source, horizon, context)
        return 1.0
    if isinstance(value, Mapping):
        if target not in value:
            raise ValueError(
                f"emit_prediction mapping does not contain target {target!r}"
            )
        value = value[target]
    if not isinstance(target, str) or not target:
        raise ValueError("emit_prediction requires a nonempty target")
    _staged_prediction(target, value, source, horizon, context)
    return 1.0


def _staged_attribute(layer, key, value, confidence, context):
    if layer not in ATTRIBUTE_LAYERS:
        raise ValueError(f"unsupported attribute layer: {layer!r}")
    if not isinstance(key, str) or not key:
        raise ValueError("emit_attribute requires a nonempty key")
    _finite_value(value, f"attribute[{layer}:{key}]")
    context.staged_attributes.append({
        "clock": int(context.snapshot.clock),
        "state_version": int(context.snapshot.version),
        "layer": layer,
        "key": key,
        "value": _copy(value),
        "confidence": confidence,
    })


def _emit_attribute(inputs, params, context):
    value = inputs[0] if inputs else MISSING
    layer = params.get("layer")
    key = params.get("key")
    if not isinstance(layer, str) or not layer:
        raise ValueError("emit_attribute requires a nonempty layer")
    confidence = params.get("confidence")
    if confidence is not None:
        if isinstance(confidence, (bool, np.bool_)):
            raise ValueError("attribute confidence must be numeric")
        confidence = float(confidence)
        if not isfinite(confidence):
            raise ValueError("attribute confidence must be finite")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("attribute confidence must lie in [0, 1]")
    if isinstance(value, Mapping) and key is None:
        if not value:
            raise ValueError("emit_attribute mapping must not be empty")
        for name, item in value.items():
            _staged_attribute(layer, name, item, confidence, context)
        return 1.0
    if isinstance(value, Mapping):
        if key not in value:
            raise ValueError(
                f"emit_attribute mapping does not contain key {key!r}"
            )
        value = value[key]
    if not isinstance(key, str) or not key:
        raise ValueError("emit_attribute requires a nonempty key")
    _staged_attribute(layer, key, value, confidence, context)
    return 1.0


def _propose_operation(inputs, params, context):
    score = inputs[0] if inputs else MISSING
    if score is MISSING:
        score = 0.0
    if not isinstance(score, (int, float, np.integer, np.floating)) or isinstance(
            score, (bool, np.bool_)) or not isfinite(float(score)):
        raise ValueError("propose_operation score must be finite")
    component = params.get("component")
    operation = params.get("operation")
    if not isinstance(component, str) or not component:
        raise ValueError("propose_operation requires component")
    if not isinstance(operation, str) or not operation:
        raise ValueError("propose_operation requires operation")
    extra = params.get("params", {})
    if not isinstance(extra, Mapping):
        raise TypeError("propose_operation params must be a mapping")
    context.staged_proposals.append({
        "clock": int(context.snapshot.clock),
        "state_version": int(context.snapshot.version),
        "component": component,
        "operation": operation,
        "score": float(score),
        "params": _copy(dict(extra)),
    })
    return 1.0


def _query_residual(inputs, params, context):
    target = params.get("target")
    if not isinstance(target, str) or not target:
        raise ValueError("query_residual requires a target")
    if target in context.residuals:
        return _copy(context.residuals[target])
    if target in context.snapshot.residuals:
        return _copy(context.snapshot.residuals[target])
    return MISSING


def _current_cost(inputs, params, context):
    return float(context.cost)


def _remaining_fuel(inputs, params, context):
    return int(max(context.max_fuel - context.steps, 0))


INTRINSIC_OPCODES = frozenset({
    "snapshot_read", "predict", "emit_prediction", "emit_attribute",
    "propose_operation", "query_residual", "current_cost", "remaining_fuel",
})


def intrinsic_specs() -> dict[str, InstructionSpec]:
    specs = default_instruction_specs()
    return {name: specs[name] for name in sorted(INTRINSIC_OPCODES)}


def default_intrinsics() -> dict[str, Callable[[tuple, Mapping[str, Any], IntrinsicContext], Any]]:
    return {
        "snapshot_read": _snapshot_read,
        "predict": _predict,
        "emit_prediction": _emit_prediction,
        "emit_attribute": _emit_attribute,
        "propose_operation": _propose_operation,
        "query_residual": _query_residual,
        "current_cost": _current_cost,
        "remaining_fuel": _remaining_fuel,
    }


__all__ = [
    "ATTRIBUTE_LAYERS",
    "INTRINSIC_OPCODES",
    "IntrinsicContext",
    "PREDICTION_SOURCES",
    "SnapshotView",
    "default_intrinsics",
    "intrinsic_specs",
    "resolve_snapshot_ref",
]
