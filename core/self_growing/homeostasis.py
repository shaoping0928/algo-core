"""Active-Set / Archive Homeostasis Pool (Kernel Invariant F5).

Prevents combinatorial branching-factor explosion and catastrophic forgetting:
  - Enforces a hard cap ``max_active_ops`` on the active operator pool visible to search.
  - When capacity is exceeded, demotes the lowest-utility active operator into ``archived``
    (preserving zero-counterexample definitions so they can be woken on demand without
    bloating daily search branching!).
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .operators import ExprNode, LiftedOperator


class HomeostasisPool:
    """Bounded active operator pool with zero-counterexample archival & wake-up."""

    def __init__(self, *, max_active_ops: int = 8, max_archived_ops: int = 64) -> None:
        self.max_active_ops = max(int(max_active_ops), 1)
        self.max_archived_ops = max(int(max_archived_ops), 1)
        self.operators: Dict[str, LiftedOperator] = {}
        self._sig_to_id: Dict[Tuple, str] = {}
        self.demotions: int = 0
        self.wakeups: int = 0
        self.protected_roots: Callable[[], Iterable[str]] = tuple

    def direct_ids(self, expr: ExprNode) -> Tuple[str, ...]:
        return tuple(name for name in expr.called_ops() if name in self.operators)

    def dependency_ids(self, roots: Iterable[str]) -> Tuple[str, ...]:
        """Local lifted definitions reached by these calls, including each root once."""
        found = {}
        pending = list(roots)
        for name in pending:
            op = self.operators.get(name)
            if op is not None and name not in found:
                found[name] = None
                pending.extend(op.body.called_ops())
        return tuple(found)

    def _required_ids(self) -> set[str]:
        # Every retained definition, even archived, must remain executable.
        required = set(self.protected_roots())
        for op in self.operators.values():
            required.update(op.body.called_ops())
        return required

    def can_admit(self, body: ExprNode) -> bool:
        """Preflight a new active definition before recording its local origin."""
        limit = self.max_active_ops + self.max_archived_ops
        if sum(op.status != "shadow" for op in self.operators.values()) < limit:
            return True
        required = self._required_ids().union(body.called_ops())
        return any(op.status != "shadow" and op.op_id not in required for op in self.operators.values())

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
        if op.status == "shadow" and not self.can_admit(op.body):
            return False
        op.status = "active"
        self.enforce_capacity(exclude={op_id})
        return True

    def enforce_capacity(self, *, exclude: set[str] | None = None) -> List[str]:
        """Enforce hard active cap by demoting lowest-utility active operators to archive."""
        excl = exclude or set()
        demoted: List[str] = []
        active = list(self.active_operators().values())
        archived = list(self.archived_operators().values())
        overflow = len(active) + len(archived) > self.max_active_ops + self.max_archived_ops
        required = self._required_ids() if overflow or len(archived) > self.max_archived_ops else set()
        if len(active) > self.max_active_ops:
            cands = [op for op in active if op.op_id not in excl]
            cands.sort(key=lambda op: (op.op_id in required, self._utility(op)))
            need = len(active) - self.max_active_ops
            for op in cands[:need]:
                op.status = "archived"
                demoted.append(op.op_id)
                self.demotions += 1

        # Also bound archive size (prefer retaining zero-counterexample definitions!)
        archived = list(self.archived_operators().values())
        if len(archived) > self.max_archived_ops:
            drop = len(archived) - self.max_archived_ops
            archived = [op for op in archived if op.op_id not in required]
            archived.sort(key=lambda o: (0 if o.counterexamples == 0 else -1, o.live_net_gain, o.mdl_gain))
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
