"""Active-Set / Archive Homeostasis Pool (Kernel Invariant F5).

Prevents combinatorial branching-factor explosion and catastrophic forgetting:
  - Enforces a hard cap ``max_active_ops`` on the active operator pool visible to search.
  - When capacity is exceeded, demotes the lowest-utility active operator into ``archived``
    (preserving zero-counterexample definitions so they can be woken on demand without
    bloating daily search branching!).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .operators import LiftedOperator


class HomeostasisPool:
    """Bounded active operator pool with zero-counterexample archival & wake-up."""

    def __init__(self, *, max_active_ops: int = 8, max_archived_ops: int = 64) -> None:
        self.max_active_ops = max(int(max_active_ops), 1)
        self.max_archived_ops = max(int(max_archived_ops), 1)
        self.operators: Dict[str, LiftedOperator] = {}
        self._sig_to_id: Dict[Tuple, str] = {}
        self.demotions: int = 0
        self.wakeups: int = 0

    def lookup_signature(self, signature: Tuple) -> Optional[LiftedOperator]:
        """Find an existing definition without waking it or changing its trial budget."""
        op_id = self._sig_to_id.get(signature)
        return self.operators.get(op_id) if op_id is not None else None

    def register_shadow(self, op: LiftedOperator) -> Tuple[LiftedOperator, bool]:
        """Register a lifted operator if its canonical structure is not already known."""
        sig = op.canonical_signature()
        existing = self.lookup_signature(sig)
        if existing is not None:
            # If it was archived, wake it up for shadow/active reuse!
            if existing.status == "archived":
                existing.status = "shadow"
                self.wakeups += 1
            return existing, False
        self.operators[op.op_id] = op
        self._sig_to_id[sig] = op.op_id
        return op, True

    def active_operators(self) -> Dict[str, LiftedOperator]:
        return {k: v for k, v in self.operators.items() if v.status == "active"}

    def shadow_operators(self) -> Dict[str, LiftedOperator]:
        return {k: v for k, v in self.operators.items() if v.status == "shadow"}

    def archived_operators(self) -> Dict[str, LiftedOperator]:
        return {k: v for k, v in self.operators.items() if v.status == "archived"}

    @staticmethod
    def _utility(op: LiftedOperator) -> Tuple[int, float, float]:
        # Protect newborn operators while their trial quota is active; then rank by live+shadow net gain
        protected = 1 if op.newborn_trials_remaining > 0 else 0
        return (protected, float(op.live_net_gain + 0.25 * op.shadow_net_gain), float(op.mdl_gain))

    def promote(self, op_id: str) -> bool:
        op = self.operators.get(op_id)
        if op is None:
            return False
        if op.status == "active":
            return True
        op.status = "active"
        self.enforce_capacity(exclude={op_id})
        return True

    def enforce_capacity(self, *, exclude: set[str] | None = None) -> List[str]:
        """Enforce hard active cap by demoting lowest-utility active operators to archive."""
        excl = exclude or set()
        demoted: List[str] = []
        active = list(self.active_operators().values())
        if len(active) > self.max_active_ops:
            cands = [op for op in active if op.op_id not in excl]
            cands.sort(key=self._utility)
            need = len(active) - self.max_active_ops
            for op in cands[:need]:
                op.status = "archived"
                demoted.append(op.op_id)
                self.demotions += 1

        # Also bound archive size (prefer retaining zero-counterexample definitions!)
        archived = list(self.archived_operators().values())
        if len(archived) > self.max_archived_ops:
            archived.sort(key=lambda o: (0 if o.counterexamples == 0 else -1, o.live_net_gain, o.mdl_gain))
            drop = len(archived) - self.max_archived_ops
            for op in archived[:drop]:
                self._sig_to_id.pop(op.canonical_signature(), None)
                self.operators.pop(op.op_id, None)
        return demoted

    def wake_archived(self, op_id: str) -> bool:
        op = self.operators.get(op_id)
        if op is None or op.status != "archived":
            return False
        op.status = "active"
        self.wakeups += 1
        self.enforce_capacity(exclude={op_id})
        return True
