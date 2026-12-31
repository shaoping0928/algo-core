"""Causal Provenance Ledger & Deduplicated Cross-Request Royalty Credit.

Reuses ``core.arch.provenance`` (``FactRef``, ``OperationRef``, ``OperationRecord``)
directly so every growth event, shadow verification, live invocation, and cross-round
royalty credit shares one verifiable causal address space.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.arch.provenance import FactRef, OperationRecord, OperationRef


@dataclass
class GrowthCreditStats:
    """Cumulative deduplicated royalty statistics for one growth-origin operation."""

    origin_ref: OperationRef
    growth_kind: str
    initial_cost: float = 0.0
    royalty_earned: float = 0.0
    credit_events: int = 0
    unique_facts_credited: int = 0
    revision_attempts: int = 0
    revision_trials: int = 0
    children: int = 0
    child_promotions: int = 0
    child_uses: int = 0
    child_gain: float = 0.
    reuse_uses: int = 0
    reuse_gain: float = 0.

    @property
    def net_value(self) -> float:
        return float(self.royalty_earned - self.initial_cost)


class ProvenanceLedger:
    """Immutable append-only causal ledger with deduplicated royalty back-propagation."""

    def __init__(self, stream: str = "self_growing", *, royalty_decay: float = 0.85, royalty_share: float = 0.50) -> None:
        self.stream = str(stream)
        self.royalty_decay = float(royalty_decay)
        self.royalty_share = float(royalty_share)
        self.records: Dict[OperationRef, OperationRecord] = {}
        self.ordered_refs: List[OperationRef] = []
        self._lane_counters: Dict[Tuple[int, str], int] = defaultdict(int)
        # Royalty accounting: deduplicated strictly by (origin_ref, fact_ref)
        self.growth_stats: Dict[OperationRef, GrowthCreditStats] = {}
        self._credited_pairs: set[Tuple[OperationRef, FactRef]] = set()
        # Aggregated per-kind royalty stats so the runtime can learn whether a growth kind pays off!
        self.kind_cost: Dict[str, float] = defaultdict(float)
        self.kind_royalty: Dict[str, float] = defaultdict(float)
        self.kind_count: Dict[str, int] = defaultdict(int)

    def next_op_ref(self, fact_index: int, lane: str) -> OperationRef:
        fact = FactRef(self.stream, int(fact_index))
        idx = self._lane_counters[(int(fact_index), str(lane))]
        self._lane_counters[(int(fact_index), str(lane))] = idx + 1
        return fact.op(str(lane), idx)

    def record(
        self,
        fact_index: int,
        lane: str,
        kind: str,
        *,
        phase: str = "decision",
        status: str = "executed",
        parents: Sequence[OperationRef] = (),
        target: str | int | None = None,
        version: str | int | None = None,
        cost: float = 0.0,
        reason: str | None = None,
        details: Optional[Dict[str, Any]] = None,
        is_growth_origin: bool = False,
    ) -> OperationRecord:
        ref = self.next_op_ref(fact_index, lane)
        rec = OperationRecord(
            ref=ref,
            kind=str(kind),
            phase=str(phase),
            status=str(status),
            parents=tuple(parents),
            target=target,
            version=version,
            reason=reason,
            cost=float(cost),
            details=dict(details or {}),
        )
        self.records[ref] = rec
        self.ordered_refs.append(ref)
        if is_growth_origin:
            self.growth_stats[ref] = GrowthCreditStats(
                origin_ref=ref,
                growth_kind=str(kind),
                initial_cost=float(cost),
            )
            self.kind_cost[str(kind)] += float(cost)
            self.kind_count[str(kind)] += 1
        return rec

    def ancestors(self, op_ref: OperationRef, *, max_depth: int = 8) -> List[Tuple[OperationRef, int]]:
        """BFS over ``parents`` returning ``(ancestor_ref, hop_distance)``."""
        out: List[Tuple[OperationRef, int]] = []
        visited = {op_ref}
        frontier: List[Tuple[OperationRef, int]] = [(op_ref, 0)]
        while frontier:
            cur, depth = frontier.pop(0)
            if depth >= max_depth:
                continue
            rec = self.records.get(cur)
            if rec is None:
                continue
            for par in rec.parents:
                if par not in visited:
                    visited.add(par)
                    out.append((par, depth + 1))
                    frontier.append((par, depth + 1))
        return out

    def credit_royalty(
        self,
        used_op_ref: OperationRef,
        fact_ref: FactRef,
        net_gain: float,
    ) -> List[Tuple[OperationRef, float]]:
        """Back-propagate a strictly positive real gain along ``parents`` to growth origins.

        Deduplicated strictly by ``(origin_ref, fact_ref)`` so one fact can NEVER
        double-credit the same ancestor even through diamond dependency graphs.
        """
        gain = float(net_gain)
        if gain <= 0.0:
            return []
        credited: List[Tuple[OperationRef, float]] = []
        # Include self if used_op_ref is itself a growth origin, plus all ancestor growth origins
        candidates = [(used_op_ref, 0)] + self.ancestors(used_op_ref)
        for ref, hop in candidates:
            st = self.growth_stats.get(ref)
            if st is None:
                continue
            pair = (ref, fact_ref)
            if pair in self._credited_pairs:
                continue
            self._credited_pairs.add(pair)
            share = gain * self.royalty_share * (self.royalty_decay ** hop)
            st.royalty_earned += share
            st.credit_events += 1
            st.unique_facts_credited += 1
            self.kind_royalty[st.growth_kind] += share
            credited.append((ref, share))
        return credited

    def revision_parent(self, ref: OperationRef) -> GrowthCreditStats | None:
        """Only a genuinely new binding has the revision as its origin."""
        record = self.records.get(ref)
        if record and ref.lane == "revise" and record.parents:
            return self.growth_stats.get(record.parents[0])
        return None

    def record_use(self, ref: OperationRef, lifted: Sequence[OperationRef], net: float) -> None:
        """One formal use per settled fact. Keep losses as well as wins.

        A direct revision and reuse via lifted code can overlap. Each source
        gets at most one reuse observation, even in a diamond. These counters
        are readings, never additional payments to the decision maker.
        """
        parent = self.revision_parent(ref)
        if parent is not None:
            parent.child_uses += 1
            parent.child_gain += net
        sources = set()
        for op in lifted:
            sources.update(p for p, _ in self.ancestors(op))
        for source in sources - {ref}:
            stats = self.growth_stats.get(source)
            if stats is not None:
                stats.reuse_uses += 1
                stats.reuse_gain += net

    def growth_kind_net_roi(self, growth_kind: str) -> float:
        """Empirical average net return per growth event of ``growth_kind``."""
        n = self.kind_count.get(growth_kind, 0)
        if n <= 0:
            return 0.0
        return float((self.kind_royalty.get(growth_kind, 0.0) - self.kind_cost.get(growth_kind, 0.0)) / n)
