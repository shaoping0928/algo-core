"""Choose a working-memory operation before accessing the backing store."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .concepts import ConceptGraph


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
