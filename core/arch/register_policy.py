"""Choose a working-memory operation before accessing the backing store."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .concepts import ConceptGraph
from .memory_runtime import OperationCandidate
from .self_observation import RegisterObservation


@dataclass(frozen=True)
class RegisterDecision:
    action: str
    load_score: float
    keep_score: float | None
    advance_score: float | None
    similarity: float


class RegisterPolicy:
    """Stream-local linear bandit over load, keep, advance and bypass.

    Only the chosen read is performed. Its target is the realized change in
    log probability relative to the unassisted predictor. Bypassing the bank
    has exactly zero gain. No task reward or imagined label is used.
    """

    def __init__(self, exploration: float = 0.25, *, concepts: ConceptGraph | None = None):
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        self.exploration = exploration
        width = 6
        self.concepts = None
        if concepts is not None:
            # Keep a fixed basis for the entire lifetime of the RLS coefficients.
            graph = ConceptGraph.restore(concepts.snapshot(concepts.roots))
            if any(n["op"] == "action" or (n["op"] == "input" and n["value"] >= 5)
                   for n in graph.nodes.values()):
                raise ValueError("operation concepts require pre-decision observations")
            self.concepts = graph
            width += len(graph.roots)
        self.inverse = {name: np.eye(width) for name in ("load", "keep", "advance")}
        self.coef = {name: np.zeros(width) for name in self.inverse}
        self.updates = {name: 0 for name in self.inverse}
        self.observations = 0
        self.decision = None
        self._pending = None

    def _score(self, action, x):
        # With a fixed confidence radius several early misses can suppress
        # both reads permanently. Grow the radius on real feedback only.
        uncertainty = math.sqrt(math.log(2 + self.observations) *
                                max(0., float(x @ self.inverse[action] @ x)))
        return float(self.coef[action] @ x) + self.exploration * uncertainty

    def choose(self, *, occupancy, similarity, confidence, match, available, successors):
        """Inspect only the current working set and cheap predictor signals."""
        x = np.array([1., occupancy, similarity, confidence, match, successors])
        if getattr(self, "concepts", None) is not None:
            x = np.concatenate((x, self.concepts.columns(x[None, 1:])[0]))
        load = self._score("load", x) if available else 0.
        keep = self._score("keep", x) if occupancy else None
        advance = self._score("advance", x) if successors else None
        options = {"bypass": 0., "load": load, "keep": keep, "advance": advance}
        action = max((op for op in options if options[op] is not None), key=options.get)
        self.decision = RegisterDecision(action, load, keep, advance, similarity)
        self._pending = (action, x)
        return action

    def settle(self, assisted, base):
        """One recursive least-squares update for the previous actual read."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        action, x = pending
        self.observations += 1
        if action == "bypass":
            return
        gain = math.log(max(float(assisted), 1e-12)) - math.log(max(float(base), 1e-12))
        inverse = self.inverse[action]
        projection = inverse @ x
        scale = projection / (1. + x @ projection)
        self.coef[action] += scale * (gain - self.coef[action] @ x)
        inverse -= np.outer(scale, projection)
        self.updates[action] += 1


@dataclass(frozen=True)
class ObservedDecision:
    """Policy output over the unified internal-operation representation."""

    candidate: OperationCandidate
    scores: tuple[tuple[OperationCandidate, float], ...]

    @property
    def action(self) -> str:
        return self.candidate.kind


class SelfObservedOperationPolicy:
    """Self-supervised bandit over observed register states.

    The only inputs are the read-only ``RegisterObservation`` snapshot and the
    structural ``OperationCandidate`` descriptors. Target ``gain`` is supplied
    by the host's prediction objective; no task reward or hand-written value
    feature is defined here.
    """

    _LEARNED_KINDS = ("read", "write", "merge", "load", "keep", "advance")

    def __init__(self, exploration: float = 0.25, *, axes=()):
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        self.exploration = float(exploration)
        cleaned = []
        for pair in axes:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("axes must be pairs of node id and offset")
            node, offset = int(pair[0]), int(pair[1])
            if node < 0 or offset < 0:
                raise ValueError("axes must be non-negative")
            cleaned.append((node, offset))
        self.axes = tuple(cleaned)
        self.projected_width = len(RegisterObservation.feature_names(self.axes))
        # [intercept, cost, slot count] + projected observation + slot relation
        self.width = 3 + self.projected_width + 8
        self.inverse = {
            name: np.eye(self.width) for name in self._LEARNED_KINDS
        }
        self.coef = {
            name: np.zeros(self.width) for name in self._LEARNED_KINDS
        }
        self.updates = {name: 0 for name in self._LEARNED_KINDS}
        self.observations = 0
        # For delayed feedback, exposure to an operation and evidence of its
        # gain arrive at different times. Only the latter fits the coefficients.
        self.executions = 0
        self.execution_inverse = {}
        self.decision = None
        self.last_features = None
        self._pending = None

    @property
    def pending(self):
        return self._pending

    def clear_pending(self):
        self._pending = None

    @staticmethod
    def _slot_features(view, candidate):
        if not candidate.slots:
            return np.zeros(8, dtype=float)
        bindings = {binding.slot: binding for binding in view.bindings}
        rows = []
        for slot in candidate.slots:
            binding = bindings.get(int(slot))
            if binding is None:
                rows.append(np.zeros(8, dtype=float))
                continue
            coverage, distance, product, comparable = binding.relation(view.query)
            similarity = (
                0.0 if binding.similarity is None
                else float(np.clip(binding.similarity, -1.0, 1.0))
            )
            age = 1.0 / (1.0 + max(float(binding.age), 0.0))
            support = max(float(binding.support), 0.0)
            support = support / (1.0 + support)
            rows.append(np.asarray([
                coverage, distance, product, comparable,
                float(binding.similarity is not None), similarity,
                age, support,
            ], dtype=float))
        return np.mean(np.stack(rows), axis=0)

    def features(self, view, candidate):
        if not isinstance(view, RegisterObservation):
            raise TypeError("self-observed control requires a RegisterObservation")
        if not isinstance(candidate, OperationCandidate):
            raise TypeError("expected an OperationCandidate")
        projected = np.asarray(view.project(self.axes), dtype=float)
        if projected.shape != (self.projected_width,):
            raise ValueError("observation feature layout changed")
        return np.concatenate((
            np.asarray([1.0, float(candidate.cost), float(len(candidate.slots))]),
            projected,
            self._slot_features(view, candidate),
        ))

    def _score(self, candidate, x):
        if candidate.kind not in self.coef:
            raise ValueError(f"unknown operation kind: {candidate.kind}")
        # Symbol-stream reads settle immediately and use the original RLS
        # confidence. FittedQ tracks each executed choice once, even when
        # the write is never read or the prediction head is still unfitted.
        inverse = self.execution_inverse.get(candidate.kind, self.inverse[candidate.kind])
        uncertainty = math.sqrt(
            math.log(2 + (self.executions or self.observations))
            * max(0.0, float(x @ inverse @ x))
        )
        return float(self.coef[candidate.kind] @ x) + self.exploration * uncertainty

    def choose(self, view, candidates):
        candidates = tuple(candidates)
        if not candidates:
            raise ValueError("at least one operation candidate is required")
        if any(not isinstance(candidate, OperationCandidate) for candidate in candidates):
            raise TypeError("candidates must be OperationCandidate values")
        best = None
        best_score = None
        best_x = None
        scores = []
        for candidate in candidates:
            x = self.features(view, candidate)
            score = 0.0 if candidate.kind == "bypass" else self._score(candidate, x)
            scores.append((candidate, float(score)))
            if best is None or score > best_score:
                best, best_score, best_x = candidate, float(score), x
        self.decision = ObservedDecision(best, tuple(scores))
        self.last_features = best_x.copy()
        self._pending = (best, best_x)
        return best

    def _update(self, kind, x, gain):
        if kind == "bypass":
            return
        if kind not in self.coef:
            raise ValueError(f"unknown operation kind: {kind}")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.width,):
            raise ValueError("operation feature layout changed")
        inverse = self.inverse[kind]
        projection = inverse @ x
        scale = projection / (1.0 + x @ projection)
        self.coef[kind] += scale * (gain - self.coef[kind] @ x)
        self.inverse[kind] = inverse - np.outer(scale, projection)
        self.updates[kind] += 1

    def settle(self, assisted, base):
        pending, self._pending = self._pending, None
        if pending is None:
            return
        candidate, x = pending
        self.observations += 1
        if candidate.kind == "bypass":
            return
        gain = (
            math.log(max(float(assisted), 1e-12))
            - math.log(max(float(base), 1e-12))
        )
        self._update(candidate.kind, x, gain)

    def settle_gain(self, gain):
        """Count a factual execution once. None means no gain target yet."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        candidate, x = pending
        self.executions += 1
        if candidate.kind == "bypass":
            return
        kind = candidate.kind
        if kind not in self.execution_inverse:
            self.execution_inverse[kind] = np.eye(self.width)
        inverse = self.execution_inverse[kind]
        projection = inverse @ x
        inverse -= np.outer(projection, projection) / (1.0 + x @ projection)
        if gain is None:
            return
        self.observations += 1
        self._update(candidate.kind, x, float(gain))

    def update(self, candidate, features, gain):
        """Update a stored candidate later, e.g. a write credited on reuse."""
        if not isinstance(candidate, OperationCandidate):
            raise TypeError("expected an OperationCandidate")
        if candidate.kind == "bypass":
            return
        self.observations += 1
        self._update(candidate.kind, features, float(gain))
