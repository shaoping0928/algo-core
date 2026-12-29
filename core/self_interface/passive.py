"""Layered passive node attributes with frequent real-feedback comparison.

The core ``State`` vector remains unchanged.  Passive readings are published to
a separate typed attribute graph keyed by core node id:

    cooccur          recent unsigned co-activity with other nodes
    association      recent signed association with currently active nodes
    memory           nearest-memory recalled next node value
    memory_match     similarity of the nearest remembered state (0..1)
    prediction       passive next-value forecast for the node
    prediction_error latest mean absolute error per node (from feedback)
    memory_error     latest mean absolute error of the memory forecast
    confidence       1 / (1 + smoothed prediction error)

The ``prediction`` attribute always comes from V2's existing predictor
(``RidgeWorldModel`` / rule-adjusted world prediction / an injected callable);
this module does not fit a second forecasting model.  The optional memory
attribute is an associative recall from bounded settled transitions, not a
replacement predictor.

This module is opt-in.  During ``System.collect_round`` it issues one frozen
forecast per real step before the environment transition and settles it
against the actual next core state.  Predictions are never written into the
core vector or input nodes, and they have no action authority.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import Dict, Mapping

import numpy as np

from ..arch.types import State


def _finite(array, name: str) -> np.ndarray:
    result = np.asarray(array, dtype=float).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


@dataclass(frozen=True)
class PassiveAttributeConfig:
    """Bounded settings for the passive attribute field."""

    memory_capacity: int = 64
    feedback_capacity: int = 128
    cooccurrence_rate: float = 0.15
    error_rate: float = 0.25
    prior_error: float = 1.0
    similarity_floor: float = 0.0

    def __post_init__(self) -> None:
        for name in ("memory_capacity", "feedback_capacity"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("cooccurrence_rate", "error_rate"):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not isfinite(float(value))
                    or not 0.0 < float(value) <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")
        value = self.similarity_floor
        if (type(value) not in (int, float) or not isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0):
            raise ValueError("similarity_floor must be in [0, 1]")
        if (type(self.prior_error) not in (int, float)
                or not isfinite(float(self.prior_error))
                or float(self.prior_error) < 0.0):
            raise ValueError("prior_error must be finite and nonnegative")
        for name in ("cooccurrence_rate", "error_rate",
                     "prior_error", "similarity_floor"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class PassiveAttribute:
    """One typed attribute living beside a core node, never inside its phi."""

    node_id: int
    kind: str
    value: object
    source: str = "passive"
    clock: int = 0
    pending: bool = False
    count: int = 0


class NodeAttributeGraph:
    """Separate attribute layers keyed by stable core node ID."""

    def __init__(self, node_bank) -> None:
        self.node_bank = node_bank
        self.node_ids = tuple(
            int(node.id) for node in node_bank.feature_nodes
            if getattr(node, "active", True)
        )
        self.layers: Dict[str, Dict[int, PassiveAttribute]] = {}

    def publish(
        self,
        node_id: int,
        kind: str,
        value,
        *,
        source: str = "passive",
        clock: int = 0,
        pending: bool = False,
    ) -> PassiveAttribute:
        node_id = int(node_id)
        if node_id not in self.node_ids:
            raise KeyError(f"unknown core node: {node_id}")
        if not isinstance(kind, str) or not kind:
            raise ValueError("attribute kind must be a nonempty string")
        if isinstance(value, np.ndarray):
            stored = value.astype(float, copy=True)
            if not np.isfinite(stored).all():
                raise ValueError("attribute vector must be finite")
        else:
            stored = float(value)
            if not isfinite(stored):
                raise ValueError("attribute value must be finite")
        layer = self.layers.setdefault(kind, {})
        previous = layer.get(node_id)
        record = PassiveAttribute(
            node_id=node_id,
            kind=kind,
            value=stored,
            source=str(source),
            clock=int(clock),
            pending=bool(pending),
            count=(previous.count + 1 if previous is not None else 1),
        )
        layer[node_id] = record
        return record

    def settle_node(self, node_id: int, kind: str) -> PassiveAttribute | None:
        layer = self.layers.get(kind)
        if layer is None:
            return None
        record = layer.get(int(node_id))
        if record is None:
            return None
        settled = replace(record, pending=False)
        layer[int(node_id)] = settled
        return settled

    def get(self, node_id: int, kind: str) -> PassiveAttribute | None:
        return self.layers.get(kind, {}).get(int(node_id))

    def value(self, node_id: int, kind: str, default=None):
        record = self.get(node_id, kind)
        if record is None:
            return default
        if isinstance(record.value, np.ndarray):
            return record.value.copy()
        return record.value

    def layer(self, kind: str) -> Dict[int, PassiveAttribute]:
        return dict(self.layers.get(kind, {}))

    def node(self, node_id: int) -> Dict[str, PassiveAttribute]:
        node_id = int(node_id)
        return {
            kind: layer[node_id]
            for kind, layer in self.layers.items()
            if node_id in layer
        }

    def snapshot(self) -> Dict[str, Dict[int, object]]:
        return {
            kind: {
                node_id: (record.value.copy()
                          if isinstance(record.value, np.ndarray)
                          else record.value)
                for node_id, record in layer.items()
            }
            for kind, layer in self.layers.items()
        }

    def clear(self) -> None:
        self.layers.clear()


class PassiveAttributeField:
    """Issue passive node forecasts before a fact and compare after it arrives.

    Layer separation is structural: the attribute graph is keyed by core node
    id and kind, and the core state vector is never mutated.  The memory stores
    only bounded, already-settled ``(state, next_state)`` pairs.
    """

    KINDS = (
        "cooccur", "association", "memory", "memory_match",
        "prediction", "prediction_error", "memory_error", "confidence",
    )

    def __init__(
        self,
        node_bank,
        config: PassiveAttributeConfig | None = None,
        edge_bank=None,
        predictor=None,
    ) -> None:
        if node_bank is None:
            raise ValueError("passive attributes require a node bank")
        self.node_bank = node_bank
        self.config = config or PassiveAttributeConfig()
        self.edge_bank = edge_bank
        self.predictor = predictor
        self.graph = NodeAttributeGraph(node_bank)
        self.nodes = tuple(
            node for node in node_bank.feature_nodes
            if getattr(node, "active", True)
        )
        if not self.nodes:
            raise ValueError("passive attributes require active nodes")
        self.node_ids = tuple(int(node.id) for node in self.nodes)
        self._index = {node_id: i for i, node_id in enumerate(self.node_ids)}
        self._error_ema = {
            node_id: float(self.config.prior_error) for node_id in self.node_ids
        }
        self._memory_error_ema = {
            node_id: float(self.config.prior_error) for node_id in self.node_ids
        }
        self._cooccur = np.zeros((len(self.nodes), len(self.nodes)), dtype=float)
        self._association = np.zeros((len(self.nodes), len(self.nodes)), dtype=float)
        self._memory: deque = deque(maxlen=self.config.memory_capacity)
        self.feedback: deque = deque(maxlen=self.config.feedback_capacity)
        self._pending = None
        self.clock = 0
        self.stats = dict(issues=0, settled=0, comparisons=0)
        self.last_report = None

    def _state_values(self, state: State) -> Dict[int, np.ndarray]:
        if not isinstance(state, State):
            raise TypeError("expected a State")
        if state.dim != int(self.node_bank.dim):
            raise ValueError(
                "state dim %d does not match node bank dim %d"
                % (state.dim, int(self.node_bank.dim))
            )
        vector = _finite(state.as_array(), "state")
        return {
            node_id: vector[node.slice].copy()
            for node_id, node in zip(self.node_ids, self.nodes)
        }

    def _activity(self, values: Mapping[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        signed = np.asarray([
            float(np.tanh(np.mean(values[node_id])))
            for node_id in self.node_ids
        ])
        magnitude = np.asarray([
            float(np.tanh(np.max(np.abs(values[node_id]))))
            if values[node_id].size else 0.0
            for node_id in self.node_ids
        ])
        return signed, magnitude

    def _memory_recall(self, vector: np.ndarray) -> tuple[np.ndarray | None, float]:
        if not self._memory:
            return None, 0.0
        dimension = max(len(vector), 1)
        norm_current = float(np.linalg.norm(vector)) / sqrt(dimension)
        best = None
        best_distance = float("inf")
        for previous, following in self._memory:
            previous = np.asarray(previous, dtype=float)
            difference = vector - previous
            if not np.isfinite(difference).all():
                continue
            distance = float(np.linalg.norm(difference)) / sqrt(dimension)
            scale = 1.0 + max(
                norm_current,
                float(np.linalg.norm(previous)) / sqrt(dimension),
            )
            normalized = distance / scale
            if normalized < best_distance:
                best_distance = normalized
                best = following
        if best is None:
            return None, 0.0
        similarity = float(np.exp(-best_distance))
        return best, similarity

    def _publish_prediction(self, node_id: int, clock: int,
                            prediction: np.ndarray, pending: bool = False) -> None:
        self.graph.publish(
            node_id, "prediction", prediction, clock=clock, pending=pending,
        )

    def _call_predictor(self, state: State, action, history):
        if self.predictor is None:
            raise ValueError(
                "passive attributes require a V2 predictor or an explicit prediction"
            )
        method = getattr(self.predictor, "predict", None)
        if callable(method):
            return method(state, action, history)
        if callable(self.predictor):
            return self.predictor(state, action, history)
        raise TypeError("passive predictor must be callable or expose predict()")

    def _prediction_values(self, prediction) -> Dict[int, np.ndarray]:
        if hasattr(prediction, "as_array") and hasattr(prediction, "dim"):
            vector = _finite(prediction.as_array(), "prediction")
        elif hasattr(prediction, "vector"):
            vector = _finite(prediction.vector, "prediction")
        elif isinstance(prediction, Mapping):
            values = {}
            for node_id, node in zip(self.node_ids, self.nodes):
                if node_id in prediction:
                    raw = prediction[node_id]
                elif node.id in prediction:
                    raw = prediction[node.id]
                else:
                    raw = prediction.get(str(node_id))
                if raw is None:
                    raise ValueError(f"missing predicted node: {node_id}")
                values[node_id] = _finite(raw, "prediction")
                if values[node_id].size != int(node.dim):
                    raise ValueError(
                        f"predicted node {node_id} width mismatch"
                    )
            return values
        else:
            vector = _finite(prediction, "prediction")
        if vector.size != int(self.node_bank.dim):
            raise ValueError(
                "prediction dim %d does not match node bank dim %d"
                % (vector.size, int(self.node_bank.dim))
            )
        return {
            node_id: vector[node.slice].copy()
            for node_id, node in zip(self.node_ids, self.nodes)
        }

    def issue(self, state: State, *, episode: int = 0, step: int = 0,
              action=None, history=None, prediction=None) -> dict:
        """Compute passive attributes using the V2 prediction for this step.

        ``prediction`` is the frozen V2 forecast (for example a State returned
        by ``RidgeWorldModel.predict`` or by the rule-adjusted world model).
        If omitted, the configured V2 predictor is called with
        ``(state, action, history)``.
        """
        if self._pending is not None:
            raise RuntimeError("settle or cancel the pending passive prediction")
        values = self._state_values(state)
        vector = _finite(state.as_array(), "state")
        if prediction is None:
            prediction = self._call_predictor(state, action, history)
        predicted_values = self._prediction_values(prediction)
        signed_activity, magnitude_activity = self._activity(values)
        cooccur = np.zeros(len(self.nodes), dtype=float)
        association = np.zeros(len(self.nodes), dtype=float)
        for i in range(len(self.nodes)):
            for j in range(len(self.nodes)):
                if i == j:
                    continue
                strength = float(magnitude_activity[j])
                cooccur[i] += abs(self._cooccur[i, j]) * strength
                association[i] += self._association[i, j] * strength
        cooccur = np.tanh(cooccur)
        association = np.tanh(association)

        recalled, similarity = self._memory_recall(vector)
        if similarity < self.config.similarity_floor:
            recalled, similarity = None, 0.0

        clock = int(self.clock)
        predictions = {}
        memory_predictions = {}
        for index, (node_id, node) in enumerate(zip(self.node_ids, self.nodes)):
            current = values[node_id]
            primary = _finite(predicted_values[node_id], "passive prediction")
            if recalled is None:
                memory_value = current.copy()
            else:
                memory_value = np.asarray(recalled[node.slice], dtype=float).copy()
            memory_value = _finite(memory_value, "memory prediction")
            predictions[node_id] = primary.copy()
            memory_predictions[node_id] = memory_value.copy()
            self.graph.publish(
                node_id, "cooccur", cooccur[index], clock=clock,
            )
            self.graph.publish(
                node_id, "association", association[index], clock=clock,
            )
            self.graph.publish(
                node_id, "memory", memory_value, clock=clock,
            )
            self.graph.publish(
                node_id, "memory_match", similarity, clock=clock,
            )
            self._publish_prediction(node_id, clock, primary, pending=True)
            self.graph.publish(
                node_id, "confidence",
                1.0 / (1.0 + self._error_ema[node_id]),
                clock=clock,
            )

        self._pending = dict(
            vector=vector.copy(),
            values=values,
            predictions=predictions,
            memory_predictions=memory_predictions,
            activity=magnitude_activity.copy(),
            signed_activity=signed_activity.copy(),
            memory_match=float(similarity),
            clock=clock,
            episode=int(episode),
            step=int(step),
            action=action,
        )
        self.clock += 1
        self.stats["issues"] += 1
        self.stats["comparisons"] += len(self.nodes)
        report = dict(
            clock=clock,
            episode=int(episode),
            step=int(step),
            nodes=len(self.nodes),
            memory_match=float(similarity),
            mean_cooccur=float(np.mean(cooccur)) if len(cooccur) else 0.0,
            mean_association=float(np.mean(np.abs(association)))
            if len(association) else 0.0,
            mean_prediction=float(np.mean([
                float(np.mean(np.abs(predictions[node_id])))
                for node_id in self.node_ids
            ])),
        )
        self.last_report = dict(report)
        return report

    def settle(self, next_state: State) -> dict | None:
        """Compare the frozen passive forecast with the actual next state."""
        if self._pending is None:
            return None
        actual_values = self._state_values(next_state)
        actual_vector = _finite(next_state.as_array(), "next state")
        pending = self._pending
        confidence_before = float(np.mean([
            1.0 / (1.0 + self._error_ema[node_id])
            for node_id in self.node_ids
        ]))
        errors_by_node = {}
        memory_errors_by_node = {}
        persistence_errors_by_node = {}
        for node_id, node in zip(self.node_ids, self.nodes):
            actual = actual_values[node_id]
            current = pending["values"][node_id]
            prediction = pending["predictions"][node_id]
            memory_value = pending["memory_predictions"][node_id]
            prediction_error = float(np.mean(np.abs(prediction - actual)))
            memory_error = float(np.mean(np.abs(memory_value - actual)))
            persistence_error = float(np.mean(np.abs(current - actual)))
            errors_by_node[node_id] = prediction_error
            memory_errors_by_node[node_id] = memory_error
            persistence_errors_by_node[node_id] = persistence_error
            rate = self.config.error_rate
            self._error_ema[node_id] = (
                (1.0 - rate) * self._error_ema[node_id]
                + rate * prediction_error
            )
            self._memory_error_ema[node_id] = (
                (1.0 - rate) * self._memory_error_ema[node_id]
                + rate * memory_error
            )
            self.graph.publish(
                node_id, "prediction_error", prediction_error,
                clock=pending["clock"],
            )
            self.graph.publish(
                node_id, "memory_error", memory_error,
                clock=pending["clock"],
            )
            self.graph.settle_node(node_id, "prediction")
            self.graph.publish(
                node_id, "confidence",
                1.0 / (1.0 + self._error_ema[node_id]),
                clock=pending["clock"],
            )

        # Co-occurrence and signed association use the real transition's
        # node changes, matching the graph's co-change semantics.  This is
        # available only after the prediction was frozen.
        change = np.asarray([
            actual_values[node_id] - pending["values"][node_id]
            for node_id in self.node_ids
        ])
        magnitude = np.tanh(np.mean(np.abs(change), axis=1))
        signed = np.tanh(np.mean(change, axis=1))
        rate = self.config.cooccurrence_rate
        self._cooccur = (
            (1.0 - rate) * self._cooccur
            + rate * np.outer(magnitude, magnitude)
        )
        np.fill_diagonal(self._cooccur, 0.0)
        self._association = (
            (1.0 - rate) * self._association
            + rate * np.outer(signed, signed)
        )
        np.fill_diagonal(self._association, 0.0)
        self._memory.append((
            pending["vector"].copy(), actual_vector.copy(),
        ))
        self._pending = None
        prediction_mae = float(np.mean(list(errors_by_node.values())))
        persistence_mae = float(np.mean(list(persistence_errors_by_node.values())))
        memory_mae = float(np.mean(list(memory_errors_by_node.values())))
        confidence_after = float(np.mean([
            1.0 / (1.0 + self._error_ema[node_id])
            for node_id in self.node_ids
        ]))
        report = dict(
            clock=pending["clock"],
            episode=pending["episode"],
            step=pending["step"],
            nodes=len(self.nodes),
            prediction_mae=prediction_mae,
            memory_mae=memory_mae,
            persistence_mae=persistence_mae,
            prediction_gain=persistence_mae - prediction_mae,
            memory_gain=persistence_mae - memory_mae,
            improved_over_persistence=bool(prediction_mae < persistence_mae),
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            memory_match=float(pending["memory_match"]),
            memory_size=len(self._memory),
            errors_by_node=errors_by_node,
            memory_errors_by_node=memory_errors_by_node,
            persistence_errors_by_node=persistence_errors_by_node,
        )
        self.feedback.append(report)
        self.stats["settled"] += 1
        self.last_report = dict(report)
        return report

    def cancel(self) -> None:
        self._pending = None

    def reset(self) -> None:
        self.graph.clear()
        for node_id in self.node_ids:
            self._error_ema[node_id] = float(self.config.prior_error)
            self._memory_error_ema[node_id] = float(self.config.prior_error)
        self._cooccur = np.zeros_like(self._cooccur)
        self._association = np.zeros_like(self._association)
        self._memory.clear()
        self.feedback.clear()
        self._pending = None
        self.clock = 0
        self.stats = dict(issues=0, settled=0, comparisons=0)
        self.last_report = None

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def node_attributes(self, node_id: int) -> Dict[str, PassiveAttribute]:
        return self.graph.node(node_id)

    def layer(self, kind: str) -> Dict[int, PassiveAttribute]:
        return self.graph.layer(kind)
