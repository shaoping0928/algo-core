"""v4.1 Autonomous Case-Storage Cultivation (Rent-Constrained Episodic Memory + Cross-Time F3 Royalty).

Provides ONE minimal, domain-free associative memory medium under F1-F5:
  - ``MemoryCase``: a stored ``(key_vec, value)`` slot that pays F2 per-step storage rent.
    Cases that get retrieved on future steps and produce real F1-verified net gain receive
    cross-time F3 royalty (offsetting rent so genuinely useful cases stay stored); unused or
    harmful cases run out of credit and automatically evaporate.
  - ``WritePolicy``: a system-cultivated storage mechanism specifying:
      * ``key_names``: which unified graph nodes (external inputs OR grown concepts) index cases
      * ``payload_kind``: ``"actual"`` (direct case recall) or ``"residual"`` (rule + exception!)
      * ``gate_kind``: ``"high_residual"`` (store exceptions/surprises) or ``"always_novel"`` (one-shot cases)
      * ``match_radius``: learned retrieval matching radius in normalized key space
    ``WritePolicy`` pays real F2 write cost at ``t1`` and receives cross-time F3 royalty at
    ``t2 > t1`` whenever its stored cases are retrieved and improve accuracy. Policies that
    fail to earn back their write+rent costs within their grace window are automatically pruned!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import OperationRef


@dataclass
class MemoryCase:
    """One stored episodic case inside ``EpisodicMemoryBank``."""

    case_id: str
    port: str
    policy_id: str
    key_names: Tuple[str, ...]
    key_vec: np.ndarray
    value: float
    payload_kind: str  # "actual" | "residual"
    created_step: int
    last_hit_step: int
    hits: int = 0
    credit: float = 0.0        # Accumulated cross-time F3 royalty
    rent_paid: float = 0.0     # Accumulated F2 storage rent
    net_gain_sum: float = 0.0  # Real live gain attributed to retrieving this case

    @property
    def balance(self) -> float:
        return self.credit - self.rent_paid


@dataclass
class WritePolicy:
    """One system-cultivated storage & retrieval mechanism competing under F2/F3/F4."""

    policy_id: str
    target_port: str
    key_names: Tuple[str, ...]
    key_scale: np.ndarray       # Normalization scale per key dimension (computed on tr ONLY)
    payload_kind: str           # "actual" | "residual"
    gate_kind: str              # "high_residual" | "always_novel"
    gate_threshold: float       # Used when gate_kind == "high_residual"
    match_radius: float         # Max normalized L2 distance for a retrieval hit
    origin_ref: OperationRef
    canonical_key: str
    status: str = "shadow"      # "shadow" | "provisional" | "consolidated" | "dormant" | "archived"
    created_step: int = 0

    # F4 shadow / live cross-time compensation accounting
    shadow_hits: int = 0
    shadow_steps: int = 0
    shadow_gains: List[float] = field(default_factory=list)
    live_hits: int = 0
    live_steps: int = 0
    live_gains: List[float] = field(default_factory=list)
    writes_made: int = 0
    write_cost_paid: float = 0.0
    royalty_earned: float = 0.0
    consolidate_windows: int = 0
    _window_gain_sum: float = 0.0
    _window_hits: int = 0

    @property
    def net_roi(self) -> float:
        return self.royalty_earned - self.write_cost_paid

    def format(self) -> str:
        ks = ",".join(self.key_names)
        if self.gate_kind == "high_residual":
            g = f"|res|>{self.gate_threshold:.2f}"
        else:
            g = "novel"
        return f"mem[{self.payload_kind}](key=({ks}), gate={g}, r={self.match_radius:.2f})"


@dataclass(frozen=True)
class MemoryReadHit:
    """Result of one F1-frozen ``mem_read`` lookup before outcome arrives."""

    policy_id: str
    case_id: str
    payload_kind: str
    stored_value: float
    predicted_value: float
    distance: float
    read_cost: float


@dataclass(frozen=True, slots=True)
class _ReplayQuery:
    index: int
    key: np.ndarray
    distances: list[float]
    origins: dict[str, int]


class ReplayKeys:
    """Key geometry shared by trials over one bounded, settled training slice."""

    def __init__(self, columns: Sequence[np.ndarray], scale: np.ndarray) -> None:
        self.keys = np.column_stack(columns).astype(np.float64, copy=False)
        # Same operation order as the live lookup. Only earlier rows can own slots.
        inv_scale = 1.0 / np.maximum(scale, 1e-4)
        diff = (self.keys[:, None, :] - self.keys[None, :, :]) * inv_scale
        matrix = np.sqrt(np.mean(diff * diff, axis=2))
        self.distances = [row[:i].tolist() for i, row in enumerate(matrix)]

    def __iter__(self) -> Iterator[_ReplayQuery]:
        # Case ids start over in each simulated bank. Never share their mapping.
        origins: dict[str, int] = {}
        for i, key in enumerate(self.keys):
            yield _ReplayQuery(i, key, self.distances[i], origins)


class EpisodicMemoryBank:
    """Rent-constrained associative case store with cross-time F3 provenance royalty."""

    def __init__(
        self,
        *,
        max_slots: int = 48,
        write_cost: float = 0.008,
        read_cost: float = 0.002,
        rent_per_step: float = 0.0008,
        grace_steps: int = 45,
        royalty_to_case: float = 0.50,
        royalty_to_policy: float = 0.40,
    ) -> None:
        self.max_slots = int(max_slots)
        self.write_cost = float(write_cost)
        self.read_cost = float(read_cost)
        self.rent_per_step = float(rent_per_step)
        self.grace_steps = int(grace_steps)
        self.royalty_to_case = float(royalty_to_case)
        self.royalty_to_policy = float(royalty_to_policy)

        self.policies: Dict[str, WritePolicy] = {}
        self.cases: Dict[str, MemoryCase] = {}
        self._next_policy_num: int = 0
        self._next_case_num: int = 0

    def allocate_policy_id(self) -> str:
        pid = f"m{self._next_policy_num}"
        self._next_policy_num += 1
        return pid

    def allocate_case_id(self) -> str:
        cid = f"c{self._next_case_num}"
        self._next_case_num += 1
        return cid

    def has_canonical_policy(self, port: str, canon: str) -> bool:
        for p in self.policies.values():
            if p.status in ("shadow", "provisional", "consolidated") and p.target_port == port and p.canonical_key == canon:
                return True
        return False

    def active_policies(self, port: Optional[str] = None) -> Dict[str, WritePolicy]:
        return {
            pid: p
            for pid, p in self.policies.items()
            if p.status in ("provisional", "consolidated") and (port is None or p.target_port == port)
        }

    def shadow_policies(self, port: Optional[str] = None) -> Dict[str, WritePolicy]:
        return {
            pid: p
            for pid, p in self.policies.items()
            if p.status == "shadow" and (port is None or p.target_port == port)
        }

    def dormant_policies(self, port: Optional[str] = None) -> Dict[str, WritePolicy]:
        return {
            pid: p
            for pid, p in self.policies.items()
            if p.status == "dormant" and (port is None or p.target_port == port)
        }

    def cases_for_policy(self, policy_id: str) -> List[MemoryCase]:
        return [c for c in self.cases.values() if c.policy_id == policy_id]

    @staticmethod
    def _extract_key(node_map: Mapping[str, float], key_names: Tuple[str, ...]) -> Optional[np.ndarray]:
        vals = []
        for nm in key_names:
            if nm not in node_map:
                return None
            v = float(node_map[nm])
            if not isfinite(v):
                return None
            vals.append(v)
        return np.asarray(vals, dtype=np.float64)

    def _match(
        self, policy: WritePolicy, key: np.ndarray, replay: Optional[_ReplayQuery], *, writing: bool
    ) -> Tuple[Optional[MemoryCase], float]:
        radius = policy.match_radius * 0.85 if writing else policy.match_radius
        best, best_dist = None, float("inf")
        if replay is None:
            inv_scale = 1.0 / np.maximum(policy.key_scale, 1e-4)
        for case in self.cases.values():
            if case.policy_id != policy.policy_id:
                continue
            if replay is None:
                diff = (key - case.key_vec) * inv_scale
                dist = float(np.sqrt(np.mean(diff * diff)))
            else:
                dist = replay.distances[replay.origins[case.case_id]]
            # Writes refresh the first match. Reads prefer the nearest, with
            # insertion order breaking ties. These differ for overlapping radii.
            if dist <= radius:
                if writing:
                    return case, dist
                if dist < best_dist:
                    best, best_dist = case, dist
        return best, best_dist

    def read_for_policy(
        self,
        policy: WritePolicy,
        node_map: Mapping[str, float],
        base_pred: float,
        *,
        _replay: Optional[_ReplayQuery] = None,
    ) -> Optional[MemoryReadHit]:
        """Execute ``mem_read(query)`` for one policy strictly BEFORE outcome arrives (F1)."""
        q = self._extract_key(node_map, policy.key_names) if _replay is None else _replay.key
        if q is None:
            return None
        best_case, best_dist = self._match(policy, q, _replay, writing=False)
        if best_case is None:
            return None
        pred = (base_pred + best_case.value) if policy.payload_kind == "residual" else best_case.value
        if not isfinite(pred) or abs(pred) > 1e7:
            return None
        return MemoryReadHit(
            policy_id=policy.policy_id,
            case_id=best_case.case_id,
            payload_kind=policy.payload_kind,
            stored_value=best_case.value,
            predicted_value=pred,
            distance=best_dist,
            read_cost=self.read_cost,
        )

    def maybe_write(
        self,
        policy: WritePolicy,
        node_map: Mapping[str, float],
        *,
        actual_y: float,
        base_pred: float,
        step: int,
        _replay: Optional[_ReplayQuery] = None,
    ) -> Tuple[Optional[MemoryCase], float]:
        """Execute ``mem_write(key, val, gate)`` AFTER outcome arrives, returning ``(case, write_cost)``."""
        if self.max_slots <= 0:
            return None, 0.0
        q = self._extract_key(node_map, policy.key_names) if _replay is None else _replay.key
        if q is None:
            return None, 0.0
        res = float(actual_y - base_pred)
        payload = res if policy.payload_kind == "residual" else float(actual_y)
        if not isfinite(payload) or abs(payload) > 1e7:
            return None, 0.0

        # Check write gate condition
        if policy.gate_kind == "high_residual":
            if abs(res) < policy.gate_threshold:
                return None, 0.0

        # Check if an existing case for this policy already matches this key
        c, _ = self._match(policy, q, _replay, writing=True)
        if c is not None:
            # Refresh the payload, never the key or its original replay row.
            if abs(c.value - payload) > 1e-3:
                c.value = 0.35 * c.value + 0.65 * payload
                c.last_hit_step = step
                policy.writes_made += 1
                policy.write_cost_paid += self.write_cost * 0.5
                return c, self.write_cost * 0.5
            return None, 0.0

        # Allocate new case slot (evicting lowest balance case if at max_slots)
        if len(self.cases) >= self.max_slots:
            victims = sorted(
                self.cases.values(),
                key=lambda c: (c.balance, c.hits, c.last_hit_step),
            )
            if policy.status == "shadow" and policy.origin_ref.lane == "review":
                victims = [case for case in victims if case.policy_id == policy.policy_id]
                if not victims:
                    return None, 0.0
            victim = victims[0]
            # Never evict a high-credit active case for an unproven shadow write
            if policy.status == "shadow" and victim.balance > 0.05:
                return None, 0.0
            self.cases.pop(victim.case_id, None)

        cid = self.allocate_case_id()
        case = MemoryCase(
            case_id=cid,
            port=policy.target_port,
            policy_id=policy.policy_id,
            key_names=policy.key_names,
            key_vec=q.copy(),
            value=payload,
            payload_kind=policy.payload_kind,
            created_step=step,
            last_hit_step=step,
            credit=0.0,
            rent_paid=0.0,
        )
        self.cases[cid] = case
        if _replay is not None:
            _replay.origins[cid] = _replay.index
        policy.writes_made += 1
        policy.write_cost_paid += self.write_cost
        return case, self.write_cost

    def settle_retrieval_credit(
        self,
        hit: MemoryReadHit,
        *,
        gain: float,
        step: int,
        is_live: bool,
    ) -> None:
        """Settle cross-time F3 royalty from retrieval outcome back to case AND its writer policy!"""
        case = self.cases.get(hit.case_id)
        policy = self.policies.get(hit.policy_id)
        if case is not None:
            case.hits += 1
            case.last_hit_step = step
            case.net_gain_sum += gain
            if gain > 0.0:
                case.credit += self.royalty_to_case * gain
            else:
                # Harmful retrieval directly penalizes the bad case so it evaporates fast
                case.credit += gain
        if policy is not None:
            if is_live:
                policy.live_hits += 1
                policy.live_gains.append(gain)
                if len(policy.live_gains) > 40:
                    del policy.live_gains[: len(policy.live_gains) - 40]
                if gain > 0.0:
                    policy.royalty_earned += self.royalty_to_policy * gain
                policy._window_hits += 1
                policy._window_gain_sum += gain
            else:
                policy.shadow_hits += 1
                policy.shadow_gains.append(gain)

    def charge_rent_and_evaporate(self, step: int) -> Tuple[float, List[str]]:
        """Deduct F2 storage rent from all stored cases and evaporate expired unpaid junk!"""
        total_rent = 0.0
        evaporated: List[str] = []
        for cid, c in list(self.cases.items()):
            pol = self.policies.get(c.policy_id)
            if pol is None or pol.status == "archived":
                self.cases.pop(cid, None)
                evaporated.append(cid)
                continue
            if pol.status == "dormant":
                # Dormant consolidated policy cases hibernate at 0 active rent
                continue
            c.rent_paid += self.rent_per_step
            if c.credit > 0.0:
                # Gentle credit decay lets obsolete cases (e.g. superseded by a compressed rule)
                # naturally lose balance and evaporate via F2 rent, while recurring landmarks stay alive!
                c.credit *= 0.95
            total_rent += self.rent_per_step
            age = step - c.created_step
            idle_age = step - c.last_hit_step
            # Beyond grace window: if case never paid back its rent (or credit decayed below rent), evaporate!
            if (age >= self.grace_steps and c.balance <= 0.0) or (c.hits >= 2 and c.net_gain_sum < -0.05) or (idle_age >= self.grace_steps * 2 and c.balance <= 0.0):
                self.cases.pop(cid, None)
                evaporated.append(cid)
        return total_rent, evaporated

    def remove_policy_cases(self, policy_id: str) -> None:
        for cid in [k for k, c in self.cases.items() if c.policy_id == policy_id]:
            self.cases.pop(cid, None)

    def summary(self) -> Dict[str, Any]:
        return {
            "n_cases": len(self.cases),
            "n_active_policies": len(self.active_policies()),
            "n_dormant_policies": len(self.dormant_policies()),
            "policies": {
                pid: {
                    "port": p.target_port,
                    "status": p.status,
                    "spec": p.format(),
                    "writes": p.writes_made,
                    "live_hits": p.live_hits,
                    "royalty": round(p.royalty_earned, 4),
                    "write_cost": round(p.write_cost_paid, 4),
                    "cases": len(self.cases_for_policy(pid)),
                }
                for pid, p in self.policies.items()
                if p.status in ("provisional", "consolidated", "dormant")
            },
        }
