"""V4 adapter for growable lifted macro-operators.

The low-level ``LiftedOperator`` and ``lift_expression`` live in
``core.self_growing.operators``. This bank lets V4 harvest, propose and track
their survival without introducing any new builtin task mechanism.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from core.arch.provenance import OperationRef

from ..operators import ExprNode, LiftedOperator, lift_expression


class LiftedOperatorBank:
    """Small lifecycle-managed bank of variable-agnostic macro operators."""

    def __init__(self, max_operators: int = 16) -> None:
        self.max_operators = max(1, int(max_operators))
        self.operators: Dict[str, LiftedOperator] = {}
        self._by_signature: Dict[Tuple[Any, ...], str] = {}

    def available(self) -> List[LiftedOperator]:
        return [
            op for op in self.operators.values()
            if op.status in ("shadow", "active")
        ]

    def operations(self) -> Dict[str, LiftedOperator]:
        return {
            op_id: op for op_id, op in self.operators.items()
            if op.status in ("shadow", "active")
        }

    def _evict_if_needed(self) -> None:
        if len(self.operators) < self.max_operators:
            return
        candidates = [op for op in self.operators.values() if op.status != "active"]
        if not candidates:
            candidates = list(self.operators.values())
        victim = min(
            candidates,
            key=lambda op: (
                op.shadow_wins + op.live_wins,
                op.shadow_net_gain + op.live_net_gain,
                -op.shadow_trials,
                op.op_id,
            ),
        )
        self.operators.pop(victim.op_id, None)
        self._by_signature.pop(victim.canonical_signature(), None)

    def consider(
        self,
        expr: Optional[ExprNode],
        origin_ref: OperationRef,
        *,
        mdl_gain: float = 0.0,
        newborn_trials: int = 4,
    ) -> Optional[LiftedOperator]:
        if expr is None:
            return None
        candidate = lift_expression(
            expr, "lop_tmp", origin_ref, mdl_gain=mdl_gain,
            newborn_trials=newborn_trials, status="shadow",
        )
        if candidate is None:
            return None
        signature = candidate.canonical_signature()
        existing_id = self._by_signature.get(signature)
        if existing_id is not None and existing_id in self.operators:
            existing = self.operators[existing_id]
            if existing.status == "archived":
                existing.status = "shadow"
                existing.shadow_trials = existing.shadow_wins = 0
                existing.shadow_net_gain = 0.0
            return existing
        self._evict_if_needed()
        num = 0
        while f"lop{num}" in self.operators:
            num += 1
        candidate.op_id = f"lop{num}"
        self.operators[candidate.op_id] = candidate
        self._by_signature[signature] = candidate.op_id
        return candidate

    def instantiate(self, op: LiftedOperator, args: Sequence[ExprNode]) -> Optional[ExprNode]:
        if len(args) != op.arity:
            return None

        def substitute(node: ExprNode) -> ExprNode:
            if node.kind == "param":
                idx = int(node.value)
                return args[idx] if 0 <= idx < len(args) else node
            if node.kind == "call":
                return ExprNode("call", node.value, tuple(substitute(a) for a in node.args))
            return node

        return substitute(op.body)

    def record_outcome(
        self,
        op_ids: Iterable[str],
        accepted: bool,
        gain: float = 0.0,
    ) -> None:
        for op_id in op_ids:
            op = self.operators.get(str(op_id))
            if op is None:
                continue
            op.shadow_trials += 1
            if accepted:
                op.shadow_wins += 1
                op.live_wins += 1
                op.live_uses += 1
                op.live_net_gain += float(gain)
                op.shadow_net_gain += float(gain)
                if op.status == "shadow" and op.shadow_wins >= 2:
                    op.status = "active"
            else:
                op.shadow_net_gain -= max(0.0, float(gain) if gain else 0.02)
                if op.shadow_trials >= op.newborn_trials_remaining + 2 and op.shadow_wins == 0:
                    op.status = "archived"

    def to_dict(
        self,
        encode_expr: Callable[[Optional[ExprNode]], Any],
        encode_ref: Callable[[OperationRef], Any],
    ) -> Dict[str, Any]:
        return {
            "max_operators": self.max_operators,
            "operators": [
                {
                    "op_id": op.op_id,
                    "arity": int(op.arity),
                    "body": encode_expr(op.body),
                    "origin_ref": encode_ref(op.origin_ref),
                    "cost": float(op.cost),
                    "mdl_gain": float(op.mdl_gain),
                    "status": op.status,
                    "newborn_trials_remaining": int(op.newborn_trials_remaining),
                    "shadow_trials": int(op.shadow_trials),
                    "shadow_wins": int(op.shadow_wins),
                    "shadow_net_gain": float(op.shadow_net_gain),
                    "live_uses": int(op.live_uses),
                    "live_wins": int(op.live_wins),
                    "live_net_gain": float(op.live_net_gain),
                    "counterexamples": int(op.counterexamples),
                }
                for op in self.operators.values()
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        decode_expr: Callable[[Any], Optional[ExprNode]],
        decode_ref: Callable[[Any], OperationRef],
    ) -> "LiftedOperatorBank":
        bank = cls(max_operators=int(data.get("max_operators", 16)))
        for row in data.get("operators", ()):
            body = decode_expr(row["body"])
            if body is None:
                continue
            op = LiftedOperator(
                op_id=str(row["op_id"]),
                arity=int(row["arity"]),
                body=body,
                origin_ref=decode_ref(row["origin_ref"]),
                cost=float(row.get("cost", 1.2)),
                mdl_gain=float(row.get("mdl_gain", 0.0)),
                status=str(row.get("status", "shadow")),
                newborn_trials_remaining=int(row.get("newborn_trials_remaining", 8)),
                shadow_trials=int(row.get("shadow_trials", 0)),
                shadow_wins=int(row.get("shadow_wins", 0)),
                shadow_net_gain=float(row.get("shadow_net_gain", 0.0)),
                live_uses=int(row.get("live_uses", 0)),
                live_wins=int(row.get("live_wins", 0)),
                live_net_gain=float(row.get("live_net_gain", 0.0)),
                counterexamples=int(row.get("counterexamples", 0)),
            )
            bank.operators[op.op_id] = op
            bank._by_signature[op.canonical_signature()] = op.op_id
        return bank
