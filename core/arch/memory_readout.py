"""Support-gated readout over first-class memory nodes.

Retrieval answers *which* records are relevant.  A readout turns those records
into a bounded residual that a caller may add to a value/pain field.  It is
deliberately not a state encoder: it does not add coordinates to ``phi`` and it
does not change the graph.

The gate is ``support / (support + prior) * exp(-uncertainty)``.  A record with
no support or high uncertainty therefore contributes little, and an empty
retrieval returns an all-zero result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .memory_nodes import MemoryGraph, MemoryNode


@dataclass
class MemoryReadoutResult:
    """One readout over the top-k retrieved records."""

    value: float = 0.0
    pain: float = 0.0
    support: float = 0.0
    uncertainty: float = 0.0
    gate: float = 0.0
    nodes: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)

    def residual(self) -> Tuple[float, float]:
        """Return the gated ``(value, pain)`` residual."""
        return self.gate * self.value, self.gate * self.pain


class MemoryReadout:
    """Aggregate retrieved memory nodes into a gated value/pain residual.

    ``value_field`` and ``pain_field`` name numeric payload entries.  For
    experience-tree frames the defaults work because frames store ``net`` and
    ``pain``.  A caller can instead pass ``value_fn`` / ``pain_fn`` for other
    payload shapes.
    """

    def __init__(
        self,
        graph: MemoryGraph,
        *,
        space: str = "hidden",
        k: int = 5,
        temperature: float = 0.1,
        support_prior: float = 1.0,
        value_field: str = "net",
        pain_field: str = "pain",
        max_value: Optional[float] = 1.0,
        max_pain: Optional[float] = 1.0,
        value_fn: Optional[Callable[[MemoryNode], Optional[float]]] = None,
        pain_fn: Optional[Callable[[MemoryNode], Optional[float]]] = None,
    ) -> None:
        self.graph = graph
        self.space = str(space)
        self.k = max(int(k), 0)
        self.temperature = max(float(temperature), 1e-6)
        self.support_prior = max(float(support_prior), 1e-9)
        self.value_field = str(value_field)
        self.pain_field = str(pain_field)
        self.max_value = (
            None if max_value is None else max(float(max_value), 0.0)
        )
        self.max_pain = (
            None if max_pain is None else max(float(max_pain), 0.0)
        )
        self.value_fn = value_fn
        self.pain_fn = pain_fn

    def _number(
        self, node: MemoryNode, field: str,
        fn: Optional[Callable[[MemoryNode], Optional[float]]],
    ) -> Optional[float]:
        raw = fn(node) if fn is not None else node.value.get(field)
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def read(
        self,
        key,
        *,
        context: Optional[Mapping[str, Any]] = None,
        before: Optional[Tuple[int, int]] = None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
    ) -> MemoryReadoutResult:
        """Retrieve and aggregate one query key.

        ``context`` / ``before`` / ``min_support`` are forwarded to
        :meth:`MemoryGraph.query`.  Callers should pass ``before`` for online
        reads so the current or future records cannot leak into the residual.
        """
        hits = self.graph.query(
            key, space=self.space, k=self.k, context=context,
            before=before, min_support=min_support, exclude=exclude,
        )
        if not hits:
            return MemoryReadoutResult()

        scores = np.asarray([score for _, score in hits], dtype=float)
        weights = np.exp((scores - scores.max()) / self.temperature)
        total = float(weights.sum())
        if total <= 1e-12:
            return MemoryReadoutResult()
        weights = weights / total

        selected = []
        for (node, score), weight in zip(hits, weights):
            value = self._number(node, self.value_field, self.value_fn)
            pain = self._number(node, self.pain_field, self.pain_fn)
            if value is None and pain is None:
                continue
            selected.append((
                node,
                float(score),
                float(weight),
                0.0 if value is None else float(value),
                0.0 if pain is None else float(pain),
            ))
        if not selected:
            return MemoryReadoutResult()

        selected_weights = np.asarray(
            [item[2] for item in selected], dtype=float,
        )
        selected_weights = selected_weights / selected_weights.sum()
        values = np.asarray([item[3] for item in selected], dtype=float)
        pains = np.asarray([item[4] for item in selected], dtype=float)
        value = float(selected_weights @ values)
        pain = float(selected_weights @ pains)

        supports = np.asarray(
            [max(float(item[0].stats.support), 0.0) for item in selected],
            dtype=float,
        )
        node_uncertainty = np.asarray(
            [max(float(item[0].stats.uncertainty), 0.0) for item in selected],
            dtype=float,
        )
        support = float(selected_weights @ supports)
        spread = float(
            np.sqrt(max(
                float(selected_weights @ (values - value) ** 2), 0.0,
            ))
        )
        uncertainty = spread + float(selected_weights @ node_uncertainty)

        gate = (
            support / (support + self.support_prior)
            * float(np.exp(-uncertainty))
        )
        gate = float(np.clip(gate, 0.0, 1.0))

        if self.max_value is not None:
            value = float(np.clip(
                value, -self.max_value, self.max_value,
            ))
        if self.max_pain is not None:
            pain = float(np.clip(pain, -self.max_pain, self.max_pain))

        return MemoryReadoutResult(
            value=value,
            pain=pain,
            support=support,
            uncertainty=uncertainty,
            gate=gate,
            nodes=[int(item[0].id) for item in selected],
            scores=[float(item[1]) for item in selected],
            weights=[float(item[2]) for item in selected],
        )
