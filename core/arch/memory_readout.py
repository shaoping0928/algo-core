"""Support-gated readout over first-class memory nodes.

Retrieval answers *which* records are relevant.  A readout turns those records
into a bounded residual that a caller may add to a value/pain field.  It is
deliberately not a state encoder: it does not add coordinates to ``phi`` and it
does not change the graph.

The gate is
``support / (support + prior) * exp(-uncertainty) * confidence * consensus``.
Confidence comes from the top retrieval score and the score margin.  Consensus
is one minus the normalised entropy of an optional payload label (for example
a retrieved category), so records that disagree contribute less even when
their numeric values are identical.  ``min_gate`` / ``min_consensus`` turn a
low-confidence read into an abstain (gate zero) instead of a weak residual.
An empty retrieval returns an all-zero result.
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
    confidence: float = 0.0
    consensus: float = 0.0
    gate: float = 0.0
    abstained: bool = False
    abstain_reason: str = ""
    nodes: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    labels: Dict[Any, float] = field(default_factory=dict)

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
        score_floor: float = 0.0,
        score_scale: float = 1.0,
        margin_scale: float = 2.0,
        min_gate: float = 0.0,
        min_consensus: float = 0.0,
        value_field: str = "net",
        pain_field: str = "pain",
        max_value: Optional[float] = 1.0,
        max_pain: Optional[float] = 1.0,
        value_fn: Optional[Callable[[MemoryNode], Optional[float]]] = None,
        pain_fn: Optional[Callable[[MemoryNode], Optional[float]]] = None,
        label_field: Optional[str] = None,
        label_fn: Optional[Callable[[MemoryNode], Any]] = None,
    ) -> None:
        self.graph = graph
        self.space = str(space)
        self.k = max(int(k), 0)
        self.temperature = max(float(temperature), 1e-6)
        self.support_prior = max(float(support_prior), 1e-9)
        self.score_floor = float(score_floor)
        self.score_scale = max(float(score_scale), 1e-6)
        self.margin_scale = max(float(margin_scale), 1e-6)
        self.min_gate = float(np.clip(min_gate, 0.0, 1.0))
        self.min_consensus = float(np.clip(min_consensus, 0.0, 1.0))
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
        self.label_field = (
            None if label_field is None else str(label_field)
        )
        self.label_fn = label_fn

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
            has_label = (
                self.label_field is not None or self.label_fn is not None
            )
            if value is None and pain is None and not has_label:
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
        total_selected = float(selected_weights.sum())
        if total_selected <= 1e-12:
            return MemoryReadoutResult()
        selected_weights = selected_weights / total_selected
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

        selected_scores = np.asarray(
            [item[1] for item in selected], dtype=float,
        )
        top_score = float(selected_scores.max())
        second_score = (
            float(np.sort(selected_scores)[-2])
            if selected_scores.size > 1 else -1.0
        )
        margin = top_score - second_score
        top_confidence = float(np.clip(
            (top_score - self.score_floor) / self.score_scale, 0.0, 1.0,
        ))
        margin_confidence = float(np.clip(
            margin / self.margin_scale, 0.0, 1.0,
        ))
        confidence = top_confidence * (0.5 + 0.5 * margin_confidence)

        consensus = 1.0
        labels: Dict[Any, float] = {}
        if self.label_field is not None or self.label_fn is not None:
            counts: Dict[Any, float] = {}
            for item, weight in zip(selected, selected_weights):
                node = item[0]
                label = (
                    self.label_fn(node) if self.label_fn is not None
                    else node.value.get(self.label_field)
                )
                try:
                    key = label if label is not None else ("node", node.id)
                    hash(key)
                except TypeError:
                    key = ("repr", repr(label))
                counts[key] = counts.get(key, 0.0) + float(weight)
            labels = dict(counts)
            if len(counts) <= 1:
                consensus = 1.0
            else:
                probs = np.asarray(list(counts.values()), dtype=float)
                entropy = float(
                    -np.sum(probs * np.log(probs + 1e-12))
                    / np.log(len(probs))
                )
                consensus = float(np.clip(1.0 - entropy, 0.0, 1.0))

        gate = (
            support / (support + self.support_prior)
            * float(np.exp(-uncertainty))
            * confidence
            * consensus
        )
        gate = float(np.clip(gate, 0.0, 1.0))

        reasons = []
        if self.min_gate > 0.0 and gate < self.min_gate:
            reasons.append("gate")
        if self.min_consensus > 0.0 and consensus < self.min_consensus:
            reasons.append("consensus")
        abstained = bool(reasons)
        if abstained:
            gate = 0.0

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
            confidence=confidence,
            consensus=consensus,
            gate=gate,
            abstained=abstained,
            abstain_reason="+".join(reasons),
            nodes=[int(item[0].id) for item in selected],
            scores=[float(item[1]) for item in selected],
            weights=[float(weight) for weight in selected_weights],
            labels=labels,
        )

    def label_distribution(self, key, **kwargs) -> Dict[Any, float]:
        """Return the retrieved label distribution as a normalised mapping."""
        return dict(self.read(key, **kwargs).labels)

    def margin_bias(
        self,
        base_scores,
        key,
        *,
        label_to_index: Mapping[Any, int],
        delta: float = 1.0,
        context: Optional[Mapping[str, Any]] = None,
        before: Optional[Tuple[int, int]] = None,
        min_support: float = 0.0,
        exclude: Iterable[int] = (),
        min_gate: float = 0.0,
        min_consensus: float = 0.0,
        result: Optional[MemoryReadoutResult] = None,
    ) -> np.ndarray:
        """Return a score-vector bias that lifts the memory label by ``delta``.

        This is the generic form of the adaptive readout used by the dialogue
        probe.  It is deliberately separate from ``read``: value/pain users
        keep the scalar residual, while categorical/logit users can ask for a
        margin-matching bias.  ``label_to_index`` maps the memory label to the
        corresponding score coordinate.  Low gate/consensus or an abstained
        read returns a zero bias.  Pass an existing ``result`` to avoid a
        second retrieval for the same key.
        """
        base = np.asarray(base_scores, dtype=float).reshape(-1)
        bias = np.zeros_like(base)
        if base.size == 0:
            return bias
        if result is None:
            result = self.read(
                key, context=context, before=before,
                min_support=min_support, exclude=exclude,
            )
        if (
            not result.labels
            or result.abstained
            or result.gate <= 0.0
            or result.gate < float(min_gate)
            or result.consensus < float(min_consensus)
        ):
            return bias
        label, mass = max(
            result.labels.items(), key=lambda item: float(item[1]),
        )
        if label not in label_to_index:
            return bias
        index = int(label_to_index[label])
        if index < 0 or index >= base.size:
            raise ValueError("memory label index out of range")
        need = max(
            0.0, float(base.max()) - float(base[index]) + float(delta),
        )
        scale = need / max(
            float(result.gate) * float(mass), 1e-6,
        )
        for label, weight in result.labels.items():
            target = label_to_index.get(label)
            if target is None:
                continue
            target = int(target)
            if 0 <= target < base.size:
                bias[target] += (
                    scale * float(result.gate) * float(weight)
                )
        return bias
