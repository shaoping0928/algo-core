"""JSON-safe checkpoint and restore for SelfInterface runtime state.

Static configuration (registered capabilities, component specs, control mode)
is intentionally not restored: a checkpoint cannot grant control authority.
Callers must configure the same capabilities/capacities and restore into an
instance with the desired current permissions.  Dynamic state (clock,
triggers, audit, attributes, residual pending/reports, graph overlay, control
receipts, replay log) is restored atomically after full validation.
"""
from __future__ import annotations

from collections import deque
from math import isfinite
from typing import Any, Mapping

import numpy as np

from .attributes import AttributeEntry
from .audit import ProgramAuditEntry
from .control import OperationReceipt
from .graph import GraphEditReceipt, _graph_key
from .isa import MISSING
from .replay import decode_replay_step, encode_replay_step
from .residual import PendingPrediction, ResidualReport, ResidualStats, _validate_origin
from .session import ProgramTrigger


CHECKPOINT_VERSION = 1
MAX_CHECKPOINT_TRIGGERS = 64


def encode_checkpoint_value(value):
    """Encode a runtime value into JSON-safe tagged primitives."""
    if value is MISSING:
        return {"$missing": True}
    if isinstance(value, np.ndarray):
        array = np.asarray(value, dtype=float)
        if not np.isfinite(array).all():
            raise ValueError("cannot checkpoint non-finite array")
        return {
            "$ndarray": {
                "shape": list(array.shape),
                "data": array.tolist(),
            }
        }
    if isinstance(value, Mapping):
        return {
            "$map": [
                [encode_checkpoint_value(key), encode_checkpoint_value(item)]
                for key, item in value.items()
            ]
        }
    if isinstance(value, tuple):
        return {
            "$tuple": [encode_checkpoint_value(item) for item in value]
        }
    if isinstance(value, list):
        return {
            "$list": [encode_checkpoint_value(item) for item in value]
        }
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not isfinite(number):
            raise ValueError("cannot checkpoint non-finite number")
        return number
    if value is None or isinstance(value, str):
        return value
    raise TypeError(
        f"unsupported checkpoint value type: {type(value).__name__}"
    )


def decode_checkpoint_value(value):
    """Decode a value produced by ``encode_checkpoint_value``."""
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, list):
        raise ValueError("untagged list in checkpoint value")
    if not isinstance(value, Mapping):
        raise ValueError("unsupported checkpoint value")
    if set(value) == {"$missing"} and value["$missing"] is True:
        return MISSING
    if set(value) == {"$ndarray"}:
        payload = value["$ndarray"]
        if not isinstance(payload, Mapping) or set(payload) != {
            "shape", "data",
        }:
            raise ValueError("malformed ndarray checkpoint payload")
        shape = payload["shape"]
        if not isinstance(shape, list) or any(
            type(item) is not int or item < 0 for item in shape
        ):
            raise ValueError("malformed ndarray shape")
        try:
            array = np.asarray(payload["data"], dtype=float)
            if list(array.shape) != shape:
                raise ValueError("ndarray shape mismatch")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("malformed ndarray data") from exc
        if not np.isfinite(array).all():
            raise ValueError("non-finite ndarray data")
        return array.copy()
    if set(value) == {"$list"}:
        payload = value["$list"]
        if not isinstance(payload, list):
            raise ValueError("malformed list checkpoint payload")
        return [decode_checkpoint_value(item) for item in payload]
    if set(value) == {"$tuple"}:
        payload = value["$tuple"]
        if not isinstance(payload, list):
            raise ValueError("malformed tuple checkpoint payload")
        return tuple(decode_checkpoint_value(item) for item in payload)
    if set(value) == {"$map"}:
        payload = value["$map"]
        if not isinstance(payload, list):
            raise ValueError("malformed map checkpoint payload")
        result = {}
        for pair in payload:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("malformed map entry")
            key = decode_checkpoint_value(pair[0])
            try:
                hash(key)
            except TypeError as exc:
                raise ValueError("unhashable checkpoint map key") from exc
            result[key] = decode_checkpoint_value(pair[1])
        return result
    raise ValueError("unrecognized checkpoint value tag")


def _mapping(value, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"checkpoint {name} must be a mapping")
    return dict(value)


def _seq(value, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"checkpoint {name} must be a list")
    return value


def _int(value, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"checkpoint {name} must be an int >= {minimum}")
    return value


def _nonempty_str(value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"checkpoint {name} must be a nonempty string")
    return value


def _finite_number(value, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise ValueError(f"checkpoint {name} must be numeric")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"checkpoint {name} must be finite")
    if nonnegative and number < 0.0:
        raise ValueError(f"checkpoint {name} must be nonnegative")
    return number


def _audit_to_obj(entry: ProgramAuditEntry) -> dict:
    return {
        "clock": entry.clock,
        "state_version": entry.state_version,
        "capability_id": entry.capability_id,
        "capability_version": entry.capability_version,
        "authority": entry.authority,
        "status": entry.status,
        "cost": entry.cost,
        "fuel_used": entry.fuel_used,
        "outputs": encode_checkpoint_value(dict(entry.outputs)),
        "staged_predictions": entry.staged_predictions,
        "staged_attributes": entry.staged_attributes,
        "staged_proposals": entry.staged_proposals,
        "staged_edge_updates": entry.staged_edge_updates,
        "staged_graph_edits": entry.staged_graph_edits,
        "error": entry.error,
    }


def _audit_from_obj(obj) -> ProgramAuditEntry:
    data = _mapping(obj, "audit entry")
    return ProgramAuditEntry(
        clock=_int(data.get("clock"), "audit.clock"),
        state_version=_int(data.get("state_version"), "audit.state_version"),
        capability_id=_nonempty_str(data.get("capability_id"), "audit.capability_id"),
        capability_version=_nonempty_str(
            data.get("capability_version"), "audit.capability_version",
        ),
        authority=_nonempty_str(data.get("authority"), "audit.authority"),
        status=_nonempty_str(data.get("status"), "audit.status"),
        cost=_finite_number(data.get("cost"), "audit.cost", nonnegative=True),
        fuel_used=_int(data.get("fuel_used"), "audit.fuel_used"),
        outputs=decode_checkpoint_value(data.get("outputs")),
        staged_predictions=_int(
            data.get("staged_predictions"), "audit.staged_predictions",
        ),
        staged_attributes=_int(
            data.get("staged_attributes"), "audit.staged_attributes",
        ),
        staged_proposals=_int(
            data.get("staged_proposals"), "audit.staged_proposals",
        ),
        staged_edge_updates=_int(
            data.get("staged_edge_updates"), "audit.staged_edge_updates",
        ),
        staged_graph_edits=_int(
            data.get("staged_graph_edits"), "audit.staged_graph_edits",
        ),
        error=data.get("error"),
    )


def _attribute_to_obj(entry: AttributeEntry) -> dict:
    return {
        "layer": entry.layer,
        "key": entry.key,
        "value": encode_checkpoint_value(entry.value),
        "clock": entry.clock,
        "status": entry.status,
        "confidence": entry.confidence,
        "source": entry.source,
        "count": entry.count,
    }


def _attribute_from_obj(obj) -> AttributeEntry:
    data = _mapping(obj, "attribute entry")
    return AttributeEntry(
        layer=_nonempty_str(data.get("layer"), "attribute.layer"),
        key=_nonempty_str(data.get("key"), "attribute.key"),
        value=decode_checkpoint_value(data.get("value")),
        clock=_int(data.get("clock"), "attribute.clock"),
        status=_nonempty_str(data.get("status"), "attribute.status"),
        confidence=data.get("confidence"),
        source=_nonempty_str(data.get("source"), "attribute.source"),
        count=_int(data.get("count"), "attribute.count", minimum=1),
    )


def _pending_to_obj(record: PendingPrediction) -> dict:
    data = {
        "prediction_id": record.prediction_id,
        "issued_clock": record.issued_clock,
        "due_clock": record.due_clock,
        "state_version": record.state_version,
        "source": record.source,
        "target": record.target,
        "predicted": encode_checkpoint_value(record.predicted),
        "baseline": encode_checkpoint_value(record.baseline),
        "horizon": record.horizon,
        "action_verified": record.action_verified,
        "capability_id": record.capability_id,
        "capability_version": record.capability_version,
    }
    # Preserve the distinction between missing legacy metadata and JSON null.
    if record.action_recorded:
        data["action_id"] = record.action_id
    return data


def _pending_from_obj(obj) -> PendingPrediction:
    data = _mapping(obj, "pending prediction")
    return PendingPrediction(
        prediction_id=_int(data.get("prediction_id"), "pending.prediction_id", minimum=1),
        issued_clock=_int(data.get("issued_clock"), "pending.issued_clock"),
        due_clock=_int(data.get("due_clock"), "pending.due_clock"),
        state_version=_int(data.get("state_version"), "pending.state_version"),
        source=_nonempty_str(data.get("source"), "pending.source"),
        target=_nonempty_str(data.get("target"), "pending.target"),
        predicted=decode_checkpoint_value(data.get("predicted")),
        baseline=decode_checkpoint_value(data.get("baseline")),
        horizon=_int(data.get("horizon"), "pending.horizon", minimum=1),
        action_id=data.get("action_id"),
        action_recorded="action_id" in data,
        action_verified=data.get("action_verified", False),
        capability_id=data.get("capability_id"),
        capability_version=data.get("capability_version"),
    )


def _report_to_obj(report: ResidualReport) -> dict:
    return {
        "prediction_id": report.prediction_id,
        "target": report.target,
        "issued_clock": report.issued_clock,
        "due_clock": report.due_clock,
        "settled_clock": report.settled_clock,
        "source": report.source,
        "status": report.status,
        "predicted": encode_checkpoint_value(report.predicted),
        "actual": encode_checkpoint_value(report.actual),
        "baseline": encode_checkpoint_value(report.baseline),
        "error": report.error,
        "baseline_error": report.baseline_error,
        "gain": report.gain,
        "improved": report.improved,
        "reason": report.reason,
        "action_id": report.action_id,
        "capability_id": report.capability_id,
        "capability_version": report.capability_version,
    }


def _report_from_obj(obj) -> ResidualReport:
    data = _mapping(obj, "residual report")
    return ResidualReport(
        prediction_id=_int(data.get("prediction_id"), "report.prediction_id", minimum=1),
        target=_nonempty_str(data.get("target"), "report.target"),
        issued_clock=_int(data.get("issued_clock"), "report.issued_clock"),
        due_clock=_int(data.get("due_clock"), "report.due_clock"),
        settled_clock=_int(data.get("settled_clock"), "report.settled_clock"),
        source=_nonempty_str(data.get("source"), "report.source"),
        status=_nonempty_str(data.get("status"), "report.status"),
        predicted=decode_checkpoint_value(data.get("predicted")),
        actual=decode_checkpoint_value(data.get("actual")),
        baseline=decode_checkpoint_value(data.get("baseline")),
        error=data.get("error"),
        baseline_error=data.get("baseline_error"),
        gain=data.get("gain"),
        improved=data.get("improved"),
        reason=data.get("reason"),
        action_id=data.get("action_id"),
        capability_id=data.get("capability_id"),
        capability_version=data.get("capability_version"),
    )


def _attribution_from_obj(obj):
    entry = _mapping(obj, "residual attribution")
    capability = entry.get("capability_id")
    version = entry.get("capability_version")
    action = entry.get("action_id")
    _validate_origin(capability, version, action)
    key = (
        capability, version,
        _nonempty_str(entry.get("target"), "attribution.target"),
        _int(entry.get("horizon"), "attribution.horizon", minimum=1), action,
    )
    baseline = entry.get("baseline_ema")
    return key, ResidualStats(
        count=_int(entry.get("count"), "attribution.count", minimum=1),
        error_ema=_finite_number(
            entry.get("error_ema"), "attribution.error_ema", nonnegative=True,
        ),
        baseline_ema=None if baseline is None else _finite_number(
            baseline, "attribution.baseline_ema", nonnegative=True,
        ),
    )


def _graph_receipt_to_obj(receipt: GraphEditReceipt) -> dict:
    return {
        "clock": receipt.clock,
        "state_version": receipt.state_version,
        "op": receipt.op,
        "src": receipt.src,
        "dst": receipt.dst,
        "kind": receipt.kind,
        "mode": receipt.mode,
        "status": receipt.status,
        "weight": receipt.weight,
        "reason": receipt.reason,
        "changed": receipt.changed,
        "host_status": receipt.host_status,
        "host_reason": receipt.host_reason,
    }


def _graph_receipt_from_obj(obj) -> GraphEditReceipt:
    data = _mapping(obj, "graph receipt")
    return GraphEditReceipt(
        clock=_int(data.get("clock"), "graph.clock"),
        state_version=_int(data.get("state_version"), "graph.state_version"),
        op=_nonempty_str(data.get("op"), "graph.op"),
        src=_nonempty_str(data.get("src"), "graph.src"),
        dst=_nonempty_str(data.get("dst"), "graph.dst"),
        kind=_nonempty_str(data.get("kind"), "graph.kind"),
        mode=_nonempty_str(data.get("mode"), "graph.mode"),
        status=_nonempty_str(data.get("status"), "graph.status"),
        weight=data.get("weight"),
        reason=data.get("reason"),
        changed=data.get("changed"),
        host_status=data.get("host_status"),
        host_reason=data.get("host_reason"),
    )


def _control_receipt_to_obj(receipt: OperationReceipt) -> dict:
    return {
        "clock": receipt.clock,
        "state_version": receipt.state_version,
        "qualified_action": receipt.qualified_action,
        "proposal_index": receipt.proposal_index,
        "mode": receipt.mode,
        "status": receipt.status,
        "score": receipt.score,
        "action_cost": receipt.action_cost,
        "params": encode_checkpoint_value(dict(receipt.params)),
        "result": (
            None if receipt.result is None
            else encode_checkpoint_value(dict(receipt.result))
        ),
        "error": receipt.error,
        "reason": receipt.reason,
    }


def _control_receipt_from_obj(obj) -> OperationReceipt:
    data = _mapping(obj, "control receipt")
    raw_result = data.get("result")
    return OperationReceipt(
        clock=_int(data.get("clock"), "control.clock"),
        state_version=_int(data.get("state_version"), "control.state_version"),
        qualified_action=_nonempty_str(
            data.get("qualified_action"), "control.qualified_action",
        ),
        proposal_index=data.get("proposal_index"),
        mode=_nonempty_str(data.get("mode"), "control.mode"),
        status=_nonempty_str(data.get("status"), "control.status"),
        score=_finite_number(data.get("score"), "control.score"),
        action_cost=_finite_number(
            data.get("action_cost"), "control.action_cost", nonnegative=True,
        ),
        params=decode_checkpoint_value(data.get("params")),
        result=(
            None if raw_result is None
            else decode_checkpoint_value(raw_result)
        ),
        error=data.get("error"),
        reason=data.get("reason"),
    )


def _trigger_to_obj(trigger: ProgramTrigger) -> dict:
    return {
        "capability_id": trigger.capability_id,
        "version": trigger.version,
        "inputs": encode_checkpoint_value(dict(trigger.inputs)),
        "input_refs": encode_checkpoint_value(dict(trigger.input_refs)),
    }


def _trigger_from_obj(obj) -> ProgramTrigger:
    data = _mapping(obj, "trigger")
    return ProgramTrigger(
        capability_id=_nonempty_str(
            data.get("capability_id"), "trigger.capability_id",
        ),
        version=data.get("version"),
        inputs=decode_checkpoint_value(data.get("inputs")),
        input_refs=decode_checkpoint_value(data.get("input_refs")),
    )


def _edge_key(obj, name: str) -> tuple[str, str, str]:
    data = _mapping(obj, name)
    parts = []
    for field in ("src", "dst", "kind"):
        value = _nonempty_str(data.get(field), f"{name}.{field}")
        if any(char.isspace() for char in value):
            raise ValueError(f"checkpoint {name}.{field} contains whitespace")
        parts.append(value)
    return tuple(parts)


def _canonical_graph_entries(weights, blocked, touched):
    """Older saves may have a weight and a later reverse association block."""
    latest = {}
    for raw in (*weights, *blocked):
        key = _graph_key(*raw)
        previous = latest.get(key)
        if previous is not None:
            if (
                raw not in touched or previous not in touched
                or touched[raw] == touched[previous]
            ):
                raise ValueError("checkpoint association edit order is ambiguous")
            if touched[raw] < touched[previous]:
                continue
        latest[key] = raw
    return (
        {key: weights[raw] for key, raw in latest.items() if raw in weights},
        {key for key, raw in latest.items() if raw in blocked},
        {key: touched[raw] for key, raw in latest.items() if raw in touched},
    )


def checkpoint_self_interface(interface) -> dict:
    """Return a JSON-safe snapshot of dynamic self-interface state."""
    if int(interface.clock) < 0:
        raise ValueError("interface clock must be nonnegative")
    capabilities = {
        capability_id: list(interface.capabilities.versions(capability_id))
        for capability_id in interface.capabilities.ids
    }
    graph = interface.edges
    residuals = interface.residuals
    return {
        "schema_version": CHECKPOINT_VERSION,
        "clock": int(interface.clock),
        "capabilities": capabilities,
        "triggers": [_trigger_to_obj(item) for item in interface.triggers],
        "audit": {
            "capacity": interface.audit.capacity,
            "entries": [
                _audit_to_obj(entry) for entry in interface.audit.entries
            ],
        },
        "attributes": {
            "capacity": interface.attributes.capacity,
            "entries": [
                _attribute_to_obj(entry)
                for entry in interface.attributes.entries
            ],
        },
        "residuals": {
            "capacity": residuals.capacity,
            "max_pending": residuals.max_pending,
            "ema_rate": residuals.ema_rate,
            "next_id": residuals._next_id,
            "pending": [_pending_to_obj(item) for item in residuals.pending],
            "reports": [_report_to_obj(item) for item in residuals.reports],
            "error_ema": dict(sorted(residuals._error_ema.items())),
            "baseline_ema": dict(sorted(residuals._baseline_ema.items())),
            "counts": dict(sorted(residuals._counts.items())),
            "attribution": [
                {
                    "capability_id": capability,
                    "capability_version": version,
                    "target": target,
                    "horizon": horizon,
                    "action_id": action,
                    "count": stats.count,
                    "error_ema": stats.error_ema,
                    "baseline_ema": stats.baseline_ema,
                }
                for (capability, version, target, horizon, action), stats
                in residuals.attribution_snapshot().items()
            ],
        },
        "edges": {
            "capacity": graph.capacity,
            "history_capacity": graph.history_capacity,
            "sequence": graph._sequence,
            "weights": [
                {
                    "src": key[0], "dst": key[1], "kind": key[2],
                    "weight": float(value),
                }
                for key, value in sorted(graph._weights.items())
            ],
            "blocked": [
                {"src": key[0], "dst": key[1], "kind": key[2]}
                for key in sorted(graph._blocked)
            ],
            "touched": [
                {
                    "src": key[0], "dst": key[1], "kind": key[2],
                    "tick": int(tick),
                }
                for key, tick in sorted(graph._touched.items())
            ],
            "receipts": [
                _graph_receipt_to_obj(item) for item in graph.receipts
            ],
        },
        "control": {
            "history_capacity": interface.control.config.history_capacity,
            "receipts": [
                _control_receipt_to_obj(item)
                for item in interface.control.receipts
            ],
        },
        "replay": {
            "capacity": interface.replay.capacity,
            "entries": [
                encode_replay_step(step)
                for step in interface.replay.entries
            ],
        },
    }


def restore_self_interface(interface, checkpoint_data) -> None:
    """Validate and atomically restore dynamic state from a checkpoint."""
    data = _mapping(checkpoint_data, "root")
    if data.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError("unsupported checkpoint schema_version")
    clock = _int(data.get("clock"), "clock")

    capabilities = _mapping(data.get("capabilities"), "capabilities")
    current_capabilities = {
        capability_id: list(interface.capabilities.versions(capability_id))
        for capability_id in interface.capabilities.ids
    }
    normalized_capabilities = {}
    for capability_id, versions in capabilities.items():
        _nonempty_str(capability_id, "capability id")
        entries = _seq(versions, "capability versions")
        normalized_capabilities[capability_id] = [
            _nonempty_str(item, "capability version") for item in entries
        ]
    if normalized_capabilities != current_capabilities:
        raise ValueError(
            "checkpoint capabilities do not match the current interface"
        )

    triggers_data = _seq(data.get("triggers"), "triggers")
    if len(triggers_data) > MAX_CHECKPOINT_TRIGGERS:
        raise ValueError("checkpoint has too many triggers")
    triggers = tuple(_trigger_from_obj(item) for item in triggers_data)
    if any(
        triggers[i] == triggers[j]
        for i in range(len(triggers))
        for j in range(i + 1, len(triggers))
    ):
        raise ValueError("checkpoint has duplicate triggers")

    audit_data = _mapping(data.get("audit"), "audit")
    audit_capacity = _int(audit_data.get("capacity"), "audit.capacity", minimum=1)
    if audit_capacity != interface.audit.capacity:
        raise ValueError("checkpoint audit capacity mismatch")
    audit_entries = [
        _audit_from_obj(item)
        for item in _seq(audit_data.get("entries"), "audit.entries")
    ]
    if len(audit_entries) > audit_capacity:
        raise ValueError("checkpoint audit entries exceed capacity")

    attributes_data = _mapping(data.get("attributes"), "attributes")
    attribute_capacity = _int(
        attributes_data.get("capacity"), "attributes.capacity", minimum=1,
    )
    if attribute_capacity != interface.attributes.capacity:
        raise ValueError("checkpoint attribute capacity mismatch")
    attribute_entries = [
        _attribute_from_obj(item)
        for item in _seq(
            attributes_data.get("entries"), "attributes.entries",
        )
    ]
    if len(attribute_entries) > attribute_capacity:
        raise ValueError("checkpoint attribute entries exceed capacity")
    attribute_map = {}
    for entry in attribute_entries:
        key = (entry.layer, entry.key)
        if key in attribute_map:
            raise ValueError("checkpoint has duplicate attribute keys")
        attribute_map[key] = entry

    residuals_data = _mapping(data.get("residuals"), "residuals")
    residuals = interface.residuals
    if _int(residuals_data.get("capacity"), "residuals.capacity", minimum=1) != residuals.capacity:
        raise ValueError("checkpoint residual capacity mismatch")
    if _int(
        residuals_data.get("max_pending"), "residuals.max_pending", minimum=1,
    ) != residuals.max_pending:
        raise ValueError("checkpoint residual max_pending mismatch")
    ema_rate = _finite_number(residuals_data.get("ema_rate"), "residuals.ema_rate")
    if not 0.0 < ema_rate <= 1.0 or abs(ema_rate - residuals.ema_rate) > 1e-12:
        raise ValueError("checkpoint residual ema_rate mismatch")
    next_id = _int(residuals_data.get("next_id"), "residuals.next_id", minimum=1)
    pending = [
        _pending_from_obj(item)
        for item in _seq(residuals_data.get("pending"), "residuals.pending")
    ]
    if len(pending) > residuals.max_pending:
        raise ValueError("checkpoint pending predictions exceed limit")
    if any(item.action_verified and clock <= item.issued_clock for item in pending):
        raise ValueError("checkpoint action verified before its transition")
    reports = [
        _report_from_obj(item)
        for item in _seq(residuals_data.get("reports"), "residuals.reports")
    ]
    if len(reports) > residuals.capacity:
        raise ValueError("checkpoint residual reports exceed capacity")
    if any(item.prediction_id >= next_id for item in pending + reports):
        raise ValueError("checkpoint residual prediction_id out of range")
    if len({item.prediction_id for item in pending + reports}) != len(pending) + len(reports):
        raise ValueError("checkpoint contains duplicate prediction IDs")

    def float_map(raw, name):
        mapping = _mapping(raw, name)
        result = {}
        for target, value in mapping.items():
            target = _nonempty_str(target, f"{name} target")
            result[target] = _finite_number(
                value, f"{name}[{target}]", nonnegative=True,
            )
        return result

    error_ema = float_map(
        residuals_data.get("error_ema"), "residuals.error_ema",
    )
    baseline_ema = float_map(
        residuals_data.get("baseline_ema"), "residuals.baseline_ema",
    )
    counts_raw = _mapping(residuals_data.get("counts"), "residuals.counts")
    counts = {}
    for target, value in counts_raw.items():
        target = _nonempty_str(target, "residuals.counts target")
        counts[target] = _int(value, f"residuals.counts[{target}]")
    if error_ema.keys() != counts.keys():
        raise ValueError("checkpoint residual count targets do not match error targets")
    attribution = {}
    origins = _seq(residuals_data.get("attribution", []), "residuals.attribution")
    if len(origins) > residuals.capacity:
        raise ValueError("checkpoint residual attribution exceeds capacity")
    for item in origins:
        key, stats = _attribution_from_obj(item)
        if key in attribution:
            raise ValueError("duplicate residual attribution key")
        if stats.count > counts.get(key[2], 0):
            raise ValueError("residual attribution exceeds target count")
        attribution[key] = stats

    edges_data = _mapping(data.get("edges"), "edges")
    graph = interface.edges
    if _int(edges_data.get("capacity"), "edges.capacity", minimum=1) != graph.capacity:
        raise ValueError("checkpoint graph capacity mismatch")
    history_capacity = _int(
        edges_data.get("history_capacity"), "edges.history_capacity", minimum=1,
    )
    if history_capacity != graph.history_capacity:
        raise ValueError("checkpoint graph history_capacity mismatch")
    sequence = _int(edges_data.get("sequence"), "edges.sequence")
    weights = {}
    for item in _seq(edges_data.get("weights"), "edges.weights"):
        data_item = _mapping(item, "edges.weights entry")
        key = _edge_key(data_item, "edges.weights")
        if key in weights:
            raise ValueError("checkpoint has duplicate edge weight key")
        weights[key] = _finite_number(data_item.get("weight"), "edge weight")
    blocked = set()
    for item in _seq(edges_data.get("blocked"), "edges.blocked"):
        key = _edge_key(item, "edges.blocked")
        if key in blocked:
            raise ValueError("checkpoint has duplicate blocked edge key")
        blocked.add(key)
    if len(weights) + len(blocked) > graph.capacity:
        raise ValueError("checkpoint graph entries exceed capacity")
    if set(weights) & blocked:
        raise ValueError("checkpoint edge cannot be both weighted and blocked")
    touched = {}
    for item in _seq(edges_data.get("touched"), "edges.touched"):
        data_item = _mapping(item, "edges.touched entry")
        key = _edge_key(data_item, "edges.touched")
        tick = _int(data_item.get("tick"), "edges.touched.tick")
        if key in touched:
            raise ValueError("checkpoint has duplicate touched edge key")
        touched[key] = tick
    if not set(touched) <= (set(weights) | blocked):
        raise ValueError("checkpoint touched keys are not stored edges")
    if touched and sequence <= max(touched.values()):
        raise ValueError("checkpoint graph sequence is behind touched ticks")
    weights, blocked, touched = _canonical_graph_entries(weights, blocked, touched)
    graph_receipts = [
        _graph_receipt_from_obj(item)
        for item in _seq(edges_data.get("receipts"), "edges.receipts")
    ]
    if len(graph_receipts) > history_capacity:
        raise ValueError("checkpoint graph receipts exceed history capacity")

    control_data = _mapping(data.get("control"), "control")
    control_capacity = _int(
        control_data.get("history_capacity"),
        "control.history_capacity",
        minimum=1,
    )
    if control_capacity != interface.control.config.history_capacity:
        raise ValueError("checkpoint control history_capacity mismatch")
    control_receipts = [
        _control_receipt_from_obj(item)
        for item in _seq(control_data.get("receipts"), "control.receipts")
    ]
    if len(control_receipts) > control_capacity:
        raise ValueError("checkpoint control receipts exceed capacity")

    replay_data = _mapping(data.get("replay"), "replay")
    replay_capacity = _int(replay_data.get("capacity"), "replay.capacity")
    if replay_capacity != interface.replay.capacity:
        raise ValueError("checkpoint replay capacity mismatch")
    replay_steps = [
        decode_replay_step(item)
        for item in _seq(replay_data.get("entries"), "replay.entries")
    ]
    if len(replay_steps) > replay_capacity:
        raise ValueError("checkpoint replay entries exceed capacity")
    if replay_capacity == 0 and replay_steps:
        raise ValueError("disabled replay log cannot contain entries")

    # All validation and reconstruction succeeded; commit atomically.
    interface.clock = clock
    interface.triggers = triggers
    interface.audit._entries = deque(
        audit_entries, maxlen=interface.audit.capacity,
    )
    interface.attributes._entries = attribute_map
    residuals._pending = list(pending)
    residuals._reports = deque(reports, maxlen=residuals.capacity)
    residuals._next_id = next_id
    residuals._error_ema = error_ema
    residuals._baseline_ema = baseline_ema
    residuals._counts = counts
    residuals._attribution = attribution
    old_host_applied = tuple(getattr(graph, "_host_applied", ()))
    graph._weights = weights
    graph._blocked = blocked
    graph._touched = touched
    graph._sequence = sequence
    graph._receipts = deque(graph_receipts, maxlen=history_capacity)
    if hasattr(graph, "_host_edge_bank") and graph._host_edge_bank is not None:
        for key in old_host_applied:
            graph._cleanup_host_key(key)
        graph._host_applied.clear()
        graph.writeback_to_edge_bank()
    interface.control._receipts = deque(
        control_receipts,
        maxlen=interface.control.config.history_capacity,
    )
    interface.replay._entries = deque(
        replay_steps, maxlen=replay_capacity,
    )


__all__ = [
    "CHECKPOINT_VERSION",
    "checkpoint_self_interface",
    "decode_checkpoint_value",
    "encode_checkpoint_value",
    "restore_self_interface",
]
