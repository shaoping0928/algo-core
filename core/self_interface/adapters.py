"""V2-facing adapters for building immutable ISA snapshot views.

The helpers here are read-only: they copy numeric state/channel/attribute
values into a ``SnapshotView`` and never mutate the V2 state, components,
passive fields or edge bank.
"""
from __future__ import annotations

import copy
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from .intrinsics import EdgeView, SnapshotView


def one_step_actions(action_space, action, horizon):
    """No action means a uniform one-step marginal, never the future action."""
    if horizon != 1:
        raise ValueError("host prediction requires horizon=1")
    if action is None:
        if not action_space:
            raise ValueError("no available external actions")
        return action_space
    if type(action) is not int or action not in action_space:
        raise ValueError(f"unknown forecast action {action!r}")
    return (action,)


def unified_forecast(model, state):
    """Bind the host's pre-decision state. No fitting, planning or component calls."""
    if model is None:
        return None
    # Retain only the numeric inputs. A host may reuse its State or its arrays
    # before a program calls the predictor (including through a bound action).
    frozen = model.graph.decode(model.graph.encode(state))

    def forecast(snapshot, action, *, targets=None, horizon=1):
        choices = one_step_actions(model.external_actions, action, horizon)
        # No internal intervention has been chosen at trigger time.
        values = np.mean([model.predict_values(frozen, a, None) for a in choices], axis=0)
        predicted = model.graph.decode(values)
        result = {"core:" + k: v for k, v in
                  _core_values(predicted, model.graph.node_bank).items()}
        inputs = dict(zip(model.graph.input_names, values[model.graph.state_dim:]))
        for name, current in snapshot.channels.items():
            if name in inputs:
                result["self:" + name] = float(inputs[name])
            elif isinstance(current, np.ndarray):
                names = [f"{name}.{i}" for i in range(current.size)]
                if all(key in inputs for key in names):
                    result["self:" + name] = np.asarray([inputs[key] for key in names])
        return result if targets is None else {key: result[key] for key in targets}

    return forecast


def _copy_value(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("snapshot values must be numeric, not bool")
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("snapshot values must be finite")
        return value.astype(float, copy=True)
    if isinstance(value, (np.integer, np.floating, int, float)):
        number = float(value)
        if not isfinite(number):
            raise ValueError("snapshot values must be finite")
        return number
    if isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=float).reshape(-1)
        if not np.isfinite(array).all():
            raise ValueError("snapshot values must be finite")
        return array.copy()
    raise ValueError(f"unsupported snapshot value type: {type(value).__name__}")


def _state_vector(state) -> np.ndarray:
    as_array = getattr(state, "as_array", None)
    if callable(as_array):
        vector = np.asarray(as_array(), dtype=float).reshape(-1)
    else:
        vector = np.asarray(getattr(state, "vector"), dtype=float).reshape(-1)
    if not np.isfinite(vector).all():
        raise ValueError("state vector must contain finite values")
    return vector


def _core_values(state, node_bank) -> dict[str, Any]:
    vector = _state_vector(state)
    core: dict[str, Any] = {}
    if node_bank is not None:
        for node in getattr(node_bank, "feature_nodes", ()):
            if not getattr(node, "active", True):
                continue
            start = int(node.start)
            stop = int(node.stop)
            if stop > vector.size or start < 0:
                raise ValueError(
                    f"node {node.id} slice [{start}:{stop}] exceeds state dim "
                    f"{vector.size}"
                )
            values = vector[start:stop]
            key = str(int(node.id))
            core[key] = float(values[0]) if values.size == 1 else values.copy()
    else:
        for index, value in enumerate(vector):
            core[str(index)] = float(value)
    for node_id, value in dict(getattr(state, "node_values", {}) or {}).items():
        key = str(int(node_id))
        if key in core:
            continue
        core[key] = _copy_value(value)
    return core


def _passive_attributes(passive) -> dict[str, Any]:
    if passive is None:
        return {}
    layers = getattr(passive, "layers", None)
    if layers is None:
        graph = getattr(passive, "graph", None)
        layers = getattr(graph, "layers", None)
    if not isinstance(layers, Mapping):
        raise TypeError("passive attributes object does not expose attribute layers")
    attributes: dict[str, Any] = {}
    for kind in sorted(layers):
        layer = layers[kind]
        if not isinstance(layer, Mapping):
            continue
        for node_id in sorted(layer):
            record = layer[node_id]
            value = getattr(record, "value", record)
            key = f"passive:core:{int(node_id)}.{kind}"
            if isinstance(value, np.ndarray):
                attributes[key] = _copy_value(
                    np.asarray(value, dtype=float).reshape(-1)
                )
            elif isinstance(value, (list, tuple)):
                array = np.asarray(value, dtype=float).reshape(-1)
                if not np.isfinite(array).all():
                    raise ValueError("attribute value must be finite")
                attributes[key] = array.copy()
            else:
                attributes[key] = _copy_value(value)
    return attributes


def _edge_bank_views(edge_bank, max_edges: int) -> tuple[EdgeView, ...]:
    raw = getattr(edge_bank, "edges", ())
    edges = raw.values() if isinstance(raw, Mapping) else raw
    candidates = []
    for edge in edges:
        source = getattr(edge, "source", None)
        target = getattr(edge, "target", None)
        kind = getattr(edge, "kind", None)
        weight = getattr(edge, "weight", None)
        if source is None or target is None or kind is None or weight is None:
            continue
        sign = -1.0 if int(getattr(edge, "sign", 1)) < 0 else 1.0
        value = float(weight) * sign
        if not isfinite(value):
            continue
        ev = EdgeView(str(int(source)), str(int(target)), str(kind), value)
        candidates.append(ev)
    candidates.sort(
        key=lambda edge: (
            -abs(edge.weight), edge.src, edge.dst, edge.kind, edge.weight,
        )
    )
    return tuple(candidates[:max_edges])


def build_snapshot_view(
    state,
    *,
    clock: int = 0,
    version: int = 0,
    node_bank=None,
    components=None,
    component_context: Mapping[str, Any] | None = None,
    component_values: Mapping[str, Any] | None = None,
    passive=None,
    program_attributes=None,
    program_edges=None,
    edge_bank=None,
    edges: Sequence[EdgeView] | None = None,
    residuals: Mapping[str, Any] | None = None,
    max_edges: int = 512,
) -> SnapshotView:
    """Build one read-only ``SnapshotView`` from current V2 objects."""

    for name, value in (("clock", clock), ("version", version)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(max_edges) is not int or max_edges < 1:
        raise ValueError("max_edges must be a positive integer")

    core = _core_values(state, node_bank)
    channels: dict[str, Any] = {}
    if component_values is None and components is not None:
        context = {} if component_context is None else dict(component_context)
        component_values = components.read(context)
    if component_values is not None:
        for name, value in component_values.items():
            if isinstance(value, np.ndarray):
                channels[name] = _copy_value(
                    np.asarray(value, dtype=float).reshape(-1)
                )
            else:
                channels[name] = _copy_value(value)
    attributes = _passive_attributes(passive)
    if program_attributes is not None:
        as_mapping = getattr(program_attributes, "as_mapping", None)
        if callable(as_mapping):
            extra_attributes = as_mapping()
        elif isinstance(program_attributes, Mapping):
            extra_attributes = program_attributes
        else:
            raise TypeError(
                "program_attributes must expose as_mapping() or be a mapping"
            )
        for key, value in extra_attributes.items():
            if not isinstance(key, str) or not key:
                raise ValueError("attribute keys must be nonempty strings")
            attributes[key] = _copy_value(value)

    if edges is not None:
        if isinstance(edges, (str, bytes)) or not isinstance(edges, Sequence):
            raise TypeError("edges must be a sequence of EdgeView")
        if len(edges) > max_edges:
            raise ValueError(
                f"explicit edges length {len(edges)} exceeds max_edges {max_edges}"
            )
        if any(not isinstance(edge, EdgeView) for edge in edges):
            raise TypeError("edges must contain EdgeView entries")
        edge_views = tuple(edges)
    elif edge_bank is not None:
        edge_views = _edge_bank_views(edge_bank, max_edges)
    else:
        edge_views = ()
    if program_edges is not None:
        snapshot_edges = getattr(program_edges, "snapshot_edges", None)
        if not callable(snapshot_edges):
            raise TypeError(
                "program_edges must expose a callable snapshot_edges()"
            )
        merged = tuple(snapshot_edges(edge_views))
        if any(not isinstance(edge, EdgeView) for edge in merged):
            raise TypeError("program_edges produced non-EdgeView entries")
        edge_views = tuple(sorted(
            merged,
            key=lambda edge: (
                -abs(edge.weight), edge.src, edge.dst, edge.kind,
                edge.weight,
            ),
        )[:max_edges])

    if residuals is None:
        residual_values = {}
    else:
        if not isinstance(residuals, Mapping):
            raise TypeError("residuals must be a mapping")
        residual_values = copy.deepcopy(dict(residuals))

    return SnapshotView(
        clock=clock,
        version=version,
        core=core,
        channels=channels,
        attributes=attributes,
        residuals=residual_values,
        edges=edge_views,
    )


__all__ = [
    "build_snapshot_view",
]
