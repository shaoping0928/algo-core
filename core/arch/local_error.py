"""Local prediction-error correction over the node/edge substrate.

The framework's correction loop is:

    predict next state -> observe real next state -> error
    -> eligible nodes/edges -> local correction

This module implements that loop as a small, task-agnostic component.  It
predicts the next state by letting every active source node propagate its
outgoing action-conditioned edges: an edge's learned ``mean_delta`` is the
target's change per unit of source activation.  Real predictions mark the
active sources in a bounded eligibility trace; when the real next state is
surprising, only edges from traced sources to targets with error are corrected.
Predictable transitions leave the edges unchanged, and imagined predictions
never write the trace or the edges.

The mechanism is opt-in.  It does not replace the batch world model; it makes
the node/edge substrate learn from next-state prediction error on real
transitions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .edges import Edge, EdgeBank
from .types import State


TraceKey = Tuple[str, int, int]


class EligibilityTrace:
    """A bounded, exponentially decaying set of eligible keys."""

    def __init__(
        self,
        max_items: int = 256,
        decay: float = 0.9,
        min_weight: float = 1e-3,
    ):
        self.max_items = max(int(max_items), 1)
        self.decay_rate = float(np.clip(decay, 0.0, 1.0))
        self.min_weight = max(float(min_weight), 0.0)
        self._weights: Dict[TraceKey, float] = {}

    def __len__(self) -> int:
        return len(self._weights)

    def __contains__(self, key: TraceKey) -> bool:
        return key in self._weights

    def weight(self, key: TraceKey) -> float:
        return float(self._weights.get(key, 0.0))

    def items(self):
        return list(self._weights.items())

    def mark(self, key: TraceKey, amount: float = 1.0) -> None:
        amount = float(amount)
        if amount <= 0.0:
            return
        weight = min(1.0, self._weights.get(key, 0.0) + amount)
        self._weights[key] = weight
        while len(self._weights) > self.max_items:
            victim = min(
                self._weights,
                key=lambda item: (self._weights[item], repr(item)),
            )
            self._weights.pop(victim, None)

    def decay(self) -> None:
        for key in list(self._weights):
            value = self._weights[key] * self.decay_rate
            if value < self.min_weight:
                self._weights.pop(key, None)
            else:
                self._weights[key] = value

    def clear(self) -> None:
        self._weights.clear()


@dataclass
class LocalPrediction:
    """A real or imagined one-step prediction and the sources it used."""

    vector: np.ndarray
    sources: Tuple[int, ...] = ()
    scales: Tuple[float, ...] = ()
    action: int = 0
    real: bool = True


class LocalTransitionLearner:
    """Predict node deltas through edges and correct them on surprising reality.

    Prediction lets each active source node propagate its outgoing edges for
    the chosen action (or its plain transition edges when no action edge
    exists).  The source activation scales the edge delta, so both self edges
    and cross-node edges participate.  Correction is a delta rule on the edge's
    ``mean_delta``: only sources that were active before the transition and
    only targets whose prediction was wrong are updated.  The eligibility
    trace bounds and decays the recent source set; correction uses the sources
    from the current prediction so an older source cannot be credited for a
    later target it did not help predict.
    """

    def __init__(
        self,
        node_bank,
        edge_bank: EdgeBank,
        trace_max: int = 256,
        trace_decay: float = 0.9,
        min_trace: float = 1e-3,
        error_threshold: float = 0.05,
        correction_rate: float = 0.5,
        activation_eps: float = 1e-6,
        lag: int = 1,
    ):
        if node_bank is None or edge_bank is None:
            raise ValueError(
                "local error correction requires a node bank and an edge bank"
            )
        self.node_bank = node_bank
        self.edge_bank = edge_bank
        self.trace = EligibilityTrace(
            max_items=trace_max,
            decay=trace_decay,
            min_weight=min_trace,
        )
        self.error_threshold = max(float(error_threshold), 0.0)
        self.correction_rate = float(np.clip(correction_rate, 0.0, 1.0))
        self.activation_eps = max(float(activation_eps), 0.0)
        self.lag = max(int(lag), 1)
        self.last_error = 0.0
        self.last_corrected = 0

    def reset(self) -> None:
        """Clear the episode-local eligibility trace."""
        self.trace.clear()
        self.last_error = 0.0
        self.last_corrected = 0

    # ---- prediction --------------------------------------------------------
    def _outgoing_edges(self, source: int, action: int) -> List[Edge]:
        source = int(source)
        action_edges = [
            edge for edge in self.edge_bank.edges_of(
                kind="action", source=source, action=int(action),
            )
            if int(edge.lag) == self.lag
        ]
        action_targets = {
            edge.target for edge in action_edges if edge.mean_delta is not None
        }
        return action_edges + [
            edge for edge in self.edge_bank.edges_of(
                kind="transition", source=source,
            )
            if int(edge.lag) == self.lag and edge.target not in action_targets
        ]

    @staticmethod
    def _activation(vector: np.ndarray, node) -> float:
        return float(np.max(np.abs(vector[node.slice])))

    def predict(
        self, state: State, action: int, real: bool = True,
    ) -> LocalPrediction:
        """Predict the next state by propagating active source edges.

        ``real=False`` is the imagined path: it may read edges, but it never
        marks the eligibility trace.
        """
        vector = state.as_array().copy()
        predicted = vector.copy()
        nodes = {int(node.id): node for node in self.node_bank.nodes}
        sources = []
        scales = []
        for source_id, node in nodes.items():
            scale = self._activation(vector, node)
            if scale <= self.activation_eps:
                continue
            sources.append(source_id)
            scales.append(scale)
            if real:
                self.trace.mark(("node", source_id, int(action)), scale)
            for edge in self._outgoing_edges(source_id, action):
                target = nodes.get(int(edge.target))
                if target is None or edge.mean_delta is None:
                    continue
                delta = np.asarray(edge.mean_delta, dtype=float).reshape(-1)
                if delta.size != target.stop - target.start:
                    continue
                predicted[target.slice] += delta * scale
        return LocalPrediction(
            vector=predicted,
            sources=tuple(sources),
            scales=tuple(scales),
            action=int(action),
            real=bool(real),
        )

    # ---- correction --------------------------------------------------------
    def observe(
        self, prediction: LocalPrediction, actual: State,
    ) -> Dict[str, object]:
        """Correct eligible edges only when the real next state is surprising."""
        if not prediction.real:
            return {
                "error": 0.0,
                "corrected": 0,
                "skipped": "imagined",
                "trace_size": len(self.trace),
            }
        actual_vector = actual.as_array()
        if actual_vector.shape != prediction.vector.shape:
            raise ValueError(
                "actual state dim %s does not match prediction dim %s"
                % (actual_vector.shape, prediction.vector.shape)
            )
        error = actual_vector - prediction.vector
        if not np.isfinite(error).all():
            raise ValueError("non-finite local prediction error")
        nodes = {int(node.id): node for node in self.node_bank.nodes}
        node_errors: Dict[int, float] = {}
        for node_id, node in nodes.items():
            node_errors[node_id] = float(np.mean(np.abs(error[node.slice])))
        overall = max(node_errors.values()) if node_errors else 0.0
        self.last_error = overall
        corrected = []
        if overall > self.error_threshold:
            eligible = []
            for source_id, scale in zip(
                prediction.sources, prediction.scales,
            ):
                source_id = int(source_id)
                if source_id not in nodes:
                    continue
                weight = self.trace.weight((
                    "node", source_id, int(prediction.action),
                ))
                if weight <= 0.0:
                    weight = float(scale)
                eligible.append((source_id, float(scale), float(weight)))
            surprising = [
                node_id for node_id, value in node_errors.items()
                if value > self.error_threshold
            ]
            if eligible and surprising:
                # Each source activation scales both the weight update and
                # its contribution to the next prediction. Bound the total
                # correction on this input to correction_rate * error, while
                # preserving the original step for low-energy inputs.
                energy = sum(weight * scale * scale for _, scale, weight in eligible)
                share = 1.0 / max(float(len(eligible)), energy)
                for source_id, scale, weight in eligible:
                    for target_id in surprising:
                        target = nodes[target_id]
                        delta = error[target.slice]
                        # The mean absolute error already exceeded the
                        # threshold. Its L2 norm cannot be smaller.
                        edge = self.edge_bank.correct_transition(
                            source_id, target_id, "action",
                            action=int(prediction.action),
                            lag=self.lag, region=None,
                            error=delta,
                            rate=(
                                self.correction_rate * weight * scale * share
                            ),
                        )
                        corrected.append(dict(
                            source=int(source_id),
                            target=int(target_id),
                            error=float(node_errors[target_id]),
                            weight=float(weight),
                            support=int(edge.support),
                        ))
        self.trace.decay()
        self.last_corrected = len(corrected)
        return {
            "error": float(overall),
            "corrected": int(len(corrected)),
            "node_errors": node_errors,
            "corrected_edges": corrected,
            "trace_size": len(self.trace),
        }
